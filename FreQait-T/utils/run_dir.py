"""
Output folders per training run:

    output/<time>/train<k>/
        checkpoints/<save_name>-<iter>.pt
        summary/          (tensorboard)
        logs/             (--log_to_file)
        settings.md       (the ablation settings + the full config)
        config.yaml       (the training config; use it with --phase test)

<time>   : off (max pooling only) | <temporal.model>-<temporal.input>[-late], e.g. transformer-both-late
           + -tcn_efd / -tcn_skl / -tcn_efd_skl when the TCN is on (model_cfg.tcn), e.g. off-tcn_efd
train<k> : a new folder for every training run (k = 1, 2, 3, ...)
"""
import os
import os.path as osp
import re
from time import localtime, strftime

import yaml

def time_name(model_cfg):
    t = model_cfg.get('temporal', {}) or {}
    tcn = model_cfg.get('tcn', {}) or {}
    suffix = ''.join(['_efd' if tcn.get('efd') else '', '_skl' if tcn.get('skeleton') else ''])
    suffix = '-tcn' + suffix if suffix else ''
    if not t.get('enable', False):
        return 'off' + suffix
    name = '{}-{}'.format(t.get('model', 'transformer'), t.get('input', 'both'))
    return (name + '-late' if t.get('fusion', 'early') == 'late' else name) + suffix


def new_train_dir(cfgs, root='output'):
    """output/<time>/train<k> with the next unused k (the folder is created)."""
    base = osp.join(root, time_name(cfgs['model_cfg']))
    os.makedirs(base, exist_ok=True)
    used = [int(m.group(1)) for d in os.listdir(base) for m in [re.fullmatch(r'train(\d+)', d)] if m]
    k = max(used, default=0) + 1
    while True:                                   # exist_ok=False: two runs started at once get different k
        path = osp.join(base, 'train{}'.format(k))
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            k += 1


def parse_ckpt(ckpt):
    """<run>/checkpoints/<save_name>-<iter>.pt -> (run folder, save_name, iter)"""
    ckpt = osp.abspath(ckpt)
    if not osp.isfile(ckpt):
        raise FileNotFoundError('checkpoint not found: {}'.format(ckpt))
    m = re.fullmatch(r'(.+)-(\d+)\.pt', osp.basename(ckpt))
    if m is None:
        raise ValueError('checkpoint name must be <save_name>-<iteration>.pt: {}'.format(ckpt))
    folder = osp.dirname(ckpt)
    run = osp.dirname(folder) if osp.basename(folder) == 'checkpoints' else folder
    return run, m.group(1), int(m.group(2))


def _get(d, path, default='-'):
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _parts(parts):
    out = []
    for p in parts or []:
        if isinstance(p, dict):
            j = p.get('joints')
            out.append('all' if j == 'all' else '{}'.format(j))
        else:
            out.append('{}'.format(p))
    return '; '.join(out)


def write_settings(cfgs, run_dir, cfg_path=''):
    """settings.md: the ablation settings that the folder names do not show, then the full config."""
    m, t, tr = cfgs['model_cfg'], cfgs['trainer_cfg'], cfgs['trainer_cfg'].get('sampler', {})
    tm = m.get('temporal', {}) or {}
    on = tm.get('enable', False)
    rows = [
        ('Folder', 'time branch', time_name(m)),
        ('Clip', 'clip_len (training clip, frames)', _get(m, 'clip_len', tr.get('frames_num_fixed'))),
        ('Augmentation', 'flip_prob', _get(m, 'augmentation.flip_prob', 0.)),
        ('TCN', 'efd / skeleton', '{} / {}'.format(_get(m, 'tcn.efd', False), _get(m, 'tcn.skeleton', False))),
        ('TCN', 'kernel / dilations / pointwise', '{} / {} / {}'.format(_get(m, 'tcn.kernel', 3),
            _get(m, 'tcn.dilations', [1, 2, 4]), _get(m, 'tcn.pointwise', True))),
        ('Temporal', 'enable', on),
        ('Temporal', 'model / input', '{} / {}'.format(tm.get('model'), tm.get('input')) if on else '-'),
        ('Temporal', 'efd_harmonics / token_dim / out_dim', '{} / {} / {}'.format(
            tm.get('efd_harmonics', 4), tm.get('token_dim'), tm.get('out_dim')) if on else '-'),
        ('Temporal', 'token_fusion (input both)', tm.get('token_fusion', 'sum') if on else '-'),
        ('Temporal', 'fusion (late_weight)', '{}{}'.format(tm.get('fusion', 'early'), ' ({})'.format(
            tm.get('late_weight', 1.0)) if tm.get('fusion', 'early') == 'late' else '') if on else '-'),
        ('Temporal', 'model settings', tm.get(tm.get('model'), {}) if on else '-'),
        ('Temporal', 'aux_loss (temporal_triplet weight)', '{} ({})'.format(tm.get('aux_loss', True), next(
            (l.get('loss_term_weight') for l in cfgs.get('loss_cfg', []) if l.get('log_prefix') == 'temporal_triplet'),
            '-')) if on else '-'),
        ('Loss', 'loss terms', ', '.join(l.get('log_prefix', '?') for l in cfgs.get('loss_cfg', []))),
        ('Train', 'optimizer', '{} lr {} wd {}'.format(_get(cfgs, 'optimizer_cfg.solver'), _get(cfgs, 'optimizer_cfg.lr'),
                                                      _get(cfgs, 'optimizer_cfg.weight_decay'))),
        ('Train', 'scheduler milestones / total_iter', '{} / {}'.format(_get(cfgs, 'scheduler_cfg.milestones'),
                                                                       t.get('total_iter'))),
        ('Train', 'batch (IDs x seqs)', tr.get('batch_size')),
        ('Data', 'dataset_root', _get(cfgs, 'data_cfg.dataset_root')),
    ]
    lines = ['# {}'.format(run_dir), '',
             '* started: {}'.format(strftime('%Y-%m-%d %H:%M:%S', localtime())),
             '* config file: {}'.format(cfg_path), '',
             '| group | setting | value |', '|---|---|---|']
    lines += ['| {} | {} | {} |'.format(g, k, str(v).replace('|', '/')) for g, k, v in rows]
    lines += ['', '## Result', '', '(fill in)', '',
              '## Full config', '', '```yaml', yaml.safe_dump(cfgs, sort_keys=False, allow_unicode=True).rstrip(), '```', '']
    with open(osp.join(run_dir, 'settings.md'), 'w') as f:
        f.write('\n'.join(lines))
    with open(osp.join(run_dir, 'config.yaml'), 'w') as f:      # exact training config, for --phase test
        yaml.safe_dump(cfgs, f, sort_keys=False, allow_unicode=True)
