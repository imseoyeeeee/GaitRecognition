"""
Run a grid of training runs one after another (or a few at once) and collect Top-1 / Top-5 / mAP.

    cd FreQait
    python sweep.py                                   # whole grid, one run at a time
    python sweep.py --parallel 2                      # two runs at once on the same GPU (ports 29501, 29502)
    python sweep.py --dry_run                         # only write the configs and print the plan
    python sweep.py --sweep_dir output/sweeps/<name>  # continue a sweep: finished combinations are skipped

Output: output/sweeps/<date-time>/
    configs/<run>.yaml   config of every run (base config + the grid values)
    logs/<run>.txt       full console output of every run
    results.csv / results.md   one row per run, updated after every run (partial results survive a crash)
        final_*: last evaluation (iteration total_iter);  best_top1 / best_iter: best Top-1 over all evaluations
        run_dir: output/<temporal>/<spatial>/train<k>/ of the run (checkpoints, settings.md)

Grid: edit GRID below (key path in the yaml -> values). Every combination is run, in this order.
SKIP: combinations that are left out.
LINKED: settings that follow from a grid value (applied after the grid values).
"""
import argparse
import copy
import csv
import itertools
import os
import os.path as osp
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

GRID = {
    'model_cfg.part_aggregation.transformer.output': ['cls', 'tokens', 'both'],
    'trainer_cfg.enable_float16': [True, False],
    'trainer_cfg.sampler.sample_type': ['fixed_ordered', 'fixed_unordered'],
}


def SKIP(combo):
    """combinations that are not run (already done elsewhere): fp16 + fixed_ordered, for every output"""
    return combo['trainer_cfg.enable_float16'] is True and combo['trainer_cfg.sampler.sample_type'] == 'fixed_ordered'


def LINKED(cfg):
    """unordered sampling: velocity must come from the original sequence (batch differences are meaningless)."""
    st = get_key(cfg, 'trainer_cfg.sampler.sample_type')
    if get_key(cfg, 'model_cfg.skeleton.use_velocity', False):
        set_key(cfg, 'model_cfg.skeleton.velocity_from', 'sequence' if 'unordered' in st else 'batch')


SHORT = {   # short names for run names / table columns
    'model_cfg.part_aggregation.transformer.output': 'output',
    'trainer_cfg.enable_float16': 'fp16',
    'trainer_cfg.sampler.sample_type': 'sampling',
}

RE_RUN_DIR = re.compile(r'Run folder: (\S+)')
RE_SUMMARY = re.compile(r'Result summary \(.*?, iteration (\d+)\)')
RE_METRIC = re.compile(r'(Top-1 accuracy|Top-5 accuracy|mAP)\s*:\s*([\d.]+)%')
METRIC_KEYS = {'Top-1 accuracy': 'top1', 'Top-5 accuracy': 'top5', 'mAP': 'mAP'}
FIELDS = ['run', 'status'] + [SHORT.get(k, k) for k in GRID] + \
         ['final_iter', 'final_top1', 'final_top5', 'final_mAP', 'best_top1', 'best_iter', 'minutes', 'run_dir']


def get_key(cfg, path, default=None):
    d = cfg
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def set_key(cfg, path, value):
    keys = path.split('.')
    d = cfg
    for k in keys[:-1]:
        if k not in d:
            raise KeyError('{} not found in the config'.format(path))
        d = d[k]
    if keys[-1] not in d:
        raise KeyError('{} not found in the config'.format(path))
    d[keys[-1]] = value


def run_name(combo):
    def v(x):
        return {True: 'T', False: 'F'}.get(x, str(x)) if isinstance(x, bool) else str(x)
    return '_'.join('{}-{}'.format(SHORT.get(k, k.split('.')[-1]), v(x)) for k, x in combo.items())


def parse_log(text):
    """-> run_dir, list of evaluations [{'iter', 'top1', 'top5', 'mAP'}]"""
    m = RE_RUN_DIR.search(text)
    run_dir = m.group(1) if m else ''
    evals, cur = [], None
    for line in text.splitlines():
        s = RE_SUMMARY.search(line)
        if s:
            cur = {'iter': int(s.group(1))}
            evals.append(cur)
            continue
        mt = RE_METRIC.search(line)
        if mt and cur is not None:
            cur[METRIC_KEYS[mt.group(1)]] = float(mt.group(2))
    return run_dir, [e for e in evals if 'top1' in e]


class Results:
    def __init__(self, sweep_dir):
        self.csv_path = osp.join(sweep_dir, 'results.csv')
        self.md_path = osp.join(sweep_dir, 'results.md')
        self.rows = {}
        self.lock = threading.Lock()
        if osp.isfile(self.csv_path):
            with open(self.csv_path) as f:
                for r in csv.DictReader(f):
                    self.rows[r['run']] = r

    def done(self, name):
        return self.rows.get(name, {}).get('status') == 'ok'

    def update(self, row, order):
        with self.lock:
            self.rows[row['run']] = row
            rows = [self.rows[n] for n in order if n in self.rows]
            with open(self.csv_path, 'w', newline='') as f:
                w = csv.DictWriter(f, FIELDS)
                w.writeheader()
                w.writerows({k: r.get(k, '') for k in FIELDS} for r in rows)
            with open(self.md_path, 'w') as f:
                f.write('| ' + ' | '.join(FIELDS) + ' |\n|' + '---|' * len(FIELDS) + '\n')
                for r in rows:
                    f.write('| ' + ' | '.join(str(r.get(k, '')) for k in FIELDS) + ' |\n')


def run_one(name, combo, cfg_path, log_path, args, port, results, order):
    cmd = [sys.executable, '-m', 'torch.distributed.launch', '--nproc_per_node=1', '--master_port={}'.format(port),
           'main.py', '--cfgs', cfg_path, '--phase', 'train', '--log_to_file']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
    row = {'run': name, 'status': 'running', **{SHORT.get(k, k): v for k, v in combo.items()}}
    results.update(row, order)
    print('[{}] start {} (port {})'.format(time.strftime('%H:%M:%S'), name, port), flush=True)
    t0 = time.time()
    with open(log_path, 'w') as log:
        code = subprocess.call(cmd, cwd=osp.dirname(osp.abspath(__file__)), env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    with open(log_path, errors='replace') as f:
        run_dir, evals = parse_log(f.read())
    row.update(run_dir=run_dir, minutes='{:.0f}'.format((time.time() - t0) / 60))
    if evals:
        last = evals[-1]
        best = max(evals, key=lambda e: e['top1'])
        row.update(final_iter=last['iter'], final_top1=last.get('top1', ''), final_top5=last.get('top5', ''),
                   final_mAP=last.get('mAP', ''), best_top1=best['top1'], best_iter=best['iter'])
    row['status'] = 'ok' if code == 0 and evals else 'failed (exit {})'.format(code)
    results.update(row, order)
    print('[{}] {} {}: final Top-1 {} / Top-5 {} / mAP {}  (best Top-1 {} @ {})'.format(
        time.strftime('%H:%M:%S'), row['status'], name, row.get('final_top1', '-'), row.get('final_top5', '-'),
        row.get('final_mAP', '-'), row.get('best_top1', '-'), row.get('best_iter', '-')), flush=True)


def main():
    p = argparse.ArgumentParser(description='FreQait grid sweep')
    p.add_argument('--cfgs', default='configs/freqait/freqait_Gait3D.yaml', help='base config')
    p.add_argument('--sweep_dir', default='', help='output folder; an existing one is continued')
    p.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES')
    p.add_argument('--port', type=int, default=29501, help='first master port (parallel runs use port, port+1, ...)')
    p.add_argument('--parallel', type=int, default=1, help='runs at the same time (same GPU)')
    p.add_argument('--dry_run', action='store_true', help='write configs and print the plan only')
    args = p.parse_args()

    here = osp.dirname(osp.abspath(__file__))
    os.chdir(here)
    with open(args.cfgs) as f:
        base = yaml.safe_load(f)
    sweep_dir = args.sweep_dir or osp.join('output', 'sweeps', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(osp.join(sweep_dir, 'configs'), exist_ok=True)
    os.makedirs(osp.join(sweep_dir, 'logs'), exist_ok=True)

    jobs = []
    for values in itertools.product(*GRID.values()):
        combo = dict(zip(GRID, values))
        if SKIP(combo):
            continue
        cfg = copy.deepcopy(base)
        for k, v in combo.items():
            set_key(cfg, k, v)
        LINKED(cfg)
        name = run_name(combo)
        cfg_path = osp.join(sweep_dir, 'configs', name + '.yaml')
        with open(cfg_path, 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        jobs.append((name, combo, cfg_path, osp.join(sweep_dir, 'logs', name + '.txt')))

    results = Results(sweep_dir)
    order = [j[0] for j in jobs]
    todo = [j for j in jobs if not results.done(j[0])]
    print('Sweep folder: {}  ({} runs, {} to do, {} at a time)'.format(sweep_dir, len(jobs), len(todo), args.parallel))
    for name, _, cfg_path, _ in jobs:
        cfg = yaml.safe_load(open(cfg_path))
        print('  {} {}  (velocity_from: {})'.format('done' if results.done(name) else 'todo', name,
                                                   get_key(cfg, 'model_cfg.skeleton.velocity_from')))
    if args.dry_run or not todo:
        return

    ports = list(range(args.port, args.port + args.parallel))
    free = list(ports)
    port_lock = threading.Lock()

    def worker(job):
        with port_lock:
            port = free.pop(0)
        try:
            run_one(*job, args, port, results, order)
        finally:
            with port_lock:
                free.append(port)

    with ThreadPoolExecutor(args.parallel) as ex:
        list(ex.map(worker, todo))
    print('Results: {}'.format(osp.join(sweep_dir, 'results.md')))


if __name__ == '__main__':
    main()
