"""
Check that the in-model normalization of FreQait-T (efd_normalize) reproduces the normalized EFD data
that FreQait 67% was trained on.

    python tools/check_efd_normalize.py --unnorm <EFD8-unnorm root> --norm <Gait3D-EFD8-pkl root> --num 200

For sampled sequences found in both roots (<root>/<ID>/<CAM>/<SEQ>/*.pkl or <root>/<ID>/<CAM>/<SEQ>.pkl):
efd_normalize(unnorm) is compared with norm per (frame, part). Parts missing in either are skipped.
Expected: almost every block matches (max |diff| ~1e-6); rare mismatches are ties of the pi ambiguity
(rotation at exactly 0 / pi) or a different pyefd version (< 1.7 has no psi folding / orientation fix).
Also reports whether the unnormalized data is start-point aligned (cross term of the 1st harmonic ~0).
"""
import argparse
import glob
import os
import os.path as osp
import pickle
import random
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from modeling.freqait_t_modules import efd_normalize                # noqa: E402


class _Unpickler(pickle.Unpickler):        # same as data/dataset.py (numpy >= 2 pkl under numpy 1.x)
    def find_class(self, module, name):
        if module.startswith('numpy._core'):
            try:
                __import__(module)
            except ModuleNotFoundError:
                module = 'numpy.core' + module[len('numpy._core'):]
        return super().find_class(module, name)


def load_pkl(path):
    with open(path, 'rb') as f:
        return _Unpickler(f).load()


def seq_pkl(root, rel):
    d = osp.join(root, rel)
    if osp.isdir(d):
        f = sorted(glob.glob(osp.join(d, '*.pkl')))
        return f[0] if f else None
    return d + '.pkl' if osp.isfile(d + '.pkl') else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unnorm', required=True)
    ap.add_argument('--norm', required=True)
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--tol', type=float, default=1e-3)
    args = ap.parse_args()

    rels = []
    for lab in sorted(os.listdir(args.unnorm)):
        for typ in sorted(os.listdir(osp.join(args.unnorm, lab))):
            for seq in sorted(os.listdir(osp.join(args.unnorm, lab, typ))):
                rels.append(osp.join(lab, typ, seq[:-4] if seq.endswith('.pkl') else seq))
    random.seed(0)
    rels = random.sample(rels, min(args.num, len(rels)))
    diffs, cross, shapes, frame_mismatch, missing = [], [], set(), 0, 0
    for rel in rels:
        fu, fn = seq_pkl(args.unnorm, rel), seq_pkl(args.norm, rel)
        if fu is None or fn is None:
            missing += 1
            continue
        u = torch.as_tensor(np.asarray(load_pkl(fu)), dtype=torch.float64)
        n = torch.as_tensor(np.asarray(load_pkl(fn)), dtype=torch.float64)
        shapes.add((tuple(u.shape[1:]), tuple(n.shape[1:])))
        if u.shape[0] != n.shape[0]:
            frame_mismatch += 1
        T, H = min(u.shape[0], n.shape[0]), min(u.shape[2], n.shape[2])
        u, n = u[:T], n[:T, :, :H]
        out = efd_normalize(u.float()).double()[:, :, :H]
        ok = (u.abs().sum((-1, -2)) > 0) & (n.abs().sum((-1, -2)) > 0)
        diffs.append((out - n).abs().amax((-1, -2))[ok])
        a, b, c, d = u[..., 0, 0], u[..., 0, 1], u[..., 0, 2], u[..., 0, 3]
        cross.append(((a * b + c * d).abs() / (a ** 2 + b ** 2 + c ** 2 + d ** 2).clamp(min=1e-12))[ok])
    d = torch.cat(diffs)
    x = torch.cat(cross)
    print('sequences checked: {}  (not found in both roots: {}, different frame counts: {})'.format(
        len(rels) - missing, missing, frame_mismatch))
    print('shapes [P, H, 4] unnorm / norm: {}'.format(sorted(shapes)))
    print('blocks (frame x part): {}'.format(d.numel()))
    print('max |efd_normalize(unnorm) - norm|: median {:.2e}  p99 {:.2e}  max {:.2e}'.format(
        d.median(), d.quantile(.99), d.max()))
    print('match (< {}): {:.2f}%'.format(args.tol, 100 * (d < args.tol).double().mean()))
    print('unnorm start-point aligned (1st-harmonic cross term / energy < 1e-4): {:.2f}%'.format(
        100 * (x < 1e-4).double().mean()))


if __name__ == '__main__':
    main()
