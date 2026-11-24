"""
Part phase coupling: a temporal module built on the cross-spectra of the body parts (temporal.type: phase_coupling).

Gait coordination = how the parts move relative to each other (left / right legs in anti-phase, arm swing
leading or lagging the legs, ...). Here that relation is computed explicitly in the frequency domain and
embedded with an MLP:

  x [B, C, T]  (PartwiseProjection: P parts x C/P channels, part-major), T = clip_len frames
   1. per-part projection  s_i = W_i^T x_i          [B, P, k, T]   k learned motion signals per part
   2. remove the mean, (window), rFFT, drop DC      S_i(f)         [B, P, k, F]
   3. cross-spectrum of every part pair i < j, normalised by the energies of both signals
        X_ij(f) = S_i(f) conj(S_j(f)) / sqrt(sum_f |S_i|^2  sum_f |S_j|^2)
      = (A_i A_j / norm) * exp(j (phi_i - phi_j)):  the phase is the phase difference of the two parts.
      A time shift of the clip multiplies every S_i(f) by the same exp(-j 2 pi f tau / T), which cancels in
      X_ij, so the feature does not depend on where in the gait cycle the clip starts.
        Re X_ij : in phase (+) / anti-phase (-)          Im X_ij : part i leads (+) / lags (-) part j
   4. (optional) normalised magnitude spectrum of every part  |S_i(f)| / sqrt(sum_f |S_i|^2)
   5. MLP  -> z [B, embed_dim]
  output: [B, C + embed_dim, 1]  (set_skip: max over frames of x, as temporal.type set, concatenated with z)
          [B, embed_dim, 1]      (set_skip false)

The frequency bins depend on the clip length, so the module always sees clip_len frames: test sequences are
cut into clip_len windows (step clip_stride) whose z are averaged, and shorter sequences are repeated to
clip_len frames (as the training sampler does). The set-pooling skip is taken over the whole sequence.
"""
import torch
import torch.nn as nn

from .p_dtfpnet import part_names


class PhaseCoupling(nn.Module):
    """
    num_nodes:   C, frame channels (P parts x C/P channels, part-major as from PartwiseProjection)
    num_parts:   P
    clip_len:    frames per clip (= trainer_cfg.sampler.frames_num_fixed); clip_stride: test window step
    signal_dim:  k learned motion signals per part
    num_freqs:   number of frequency bins used after DC (None: all, clip_len // 2)
    pairs:       'same' -> signal a of part i with signal a of part j;  'all' -> every (a, b) signal pair
    part_spectrum: also use the normalised magnitude spectrum of every part
    window:      'none' | 'hann'  (Hann: less leakage, but measured less stable under clip shifts:
                 relative std of the cross-spectrum over shifted crops 0.02-0.27 none vs 0.22-0.33 hann)
    hidden_dim / embed_dim / dropout: MLP
    set_skip:    concatenate the set-pooled frame features (max over frames) with z
    """

    def __init__(self, num_nodes=1024, num_parts=8, clip_len=30, clip_stride=15, signal_dim=4, num_freqs=None,
                 pairs='same', part_spectrum=True, window='none', hidden_dim=512, embed_dim=256, dropout=0.3,
                 set_skip=True, eps=1e-6):
        super().__init__()
        assert num_nodes % num_parts == 0, 'part_aggregation.out_dim must be divisible by num_parts'
        assert clip_len and clip_len >= 4, 'phase_coupling needs a fixed clip_len (>= 4 frames)'
        assert pairs in ('same', 'all'), "phase_coupling.pairs must be 'same' or 'all'"
        assert window in ('hann', 'none'), "phase_coupling.window must be 'hann' or 'none'"
        P, Cp, k = num_parts, num_nodes // num_parts, signal_dim
        F_all = clip_len // 2
        F = F_all if num_freqs is None else int(num_freqs)
        assert 1 <= F <= F_all, 'phase_coupling.num_freqs must be in [1, {}] for clip_len {}'.format(F_all, clip_len)
        self.P, self.Cp, self.k, self.F = P, Cp, k, F
        self.clip_len, self.clip_stride = clip_len, clip_stride
        self.pairs, self.part_spectrum, self.set_skip, self.eps = pairs, part_spectrum, set_skip, eps
        self.out_dim = (num_nodes if set_skip else 0) + embed_dim

        self.proj = nn.Parameter(torch.randn(P, Cp, k) / Cp ** 0.5)          # W_i: [C/P, k] per part
        ii, jj = torch.triu_indices(P, P, 1)
        self.register_buffer('pair_i', ii, persistent=False)
        self.register_buffer('pair_j', jj, persistent=False)
        win = torch.hann_window(clip_len, periodic=True) if window == 'hann' else torch.ones(clip_len)
        self.register_buffer('window', win, persistent=False)

        n_pair = ii.numel()
        n_sig = k if pairs == 'same' else k * k
        self.cross_dim = n_pair * n_sig * F * 2                               # Re, Im
        self.spec_dim = P * k * F if part_spectrum else 0
        in_dim = self.cross_dim + self.spec_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim), nn.LayerNorm(embed_dim))       # LN: same scale as the set features

    # ------------------------------------------------------------------ features
    def spectral_features(self, x):
        """x [B, C, clip_len] -> (cross [B, pairs, n_sig, F] complex, mag [B, P, k, F] or None), fp32"""
        B, C, L = x.shape
        with torch.cuda.amp.autocast(enabled=False):
            s = torch.einsum('bpcl,pck->bpkl', x.float().view(B, self.P, self.Cp, L), self.proj.float())
            s = (s - s.mean(-1, keepdim=True)) * self.window
            S = torch.fft.rfft(s, dim=-1)[..., 1:1 + self.F]                 # [B, P, k, F], no DC
            Ek = (S.real ** 2 + S.imag ** 2).sum(-1) + self.eps              # [B, P, k] energy of each signal
            Si, Sj = S[:, self.pair_i], S[:, self.pair_j]                    # [B, pairs, k, F]
            Ei, Ej = Ek[:, self.pair_i], Ek[:, self.pair_j]                  # [B, pairs, k]
            if self.pairs == 'same':
                cross = Si * Sj.conj() / (Ei * Ej).sqrt().unsqueeze(-1)      # [B, pairs, k, F]
            else:
                cross = torch.einsum('bnaf,bncf->bnacf', Si, Sj.conj())
                cross = cross / (Ei.unsqueeze(-1) * Ej.unsqueeze(-2)).sqrt().unsqueeze(-1)
                cross = cross.flatten(2, 3)                                  # [B, pairs, k*k, F]
            mag = S.abs() / Ek.sqrt().unsqueeze(-1) if self.part_spectrum else None
        return cross, mag

    def _embed(self, x):
        """x [B, C, clip_len] -> z [B, embed_dim]"""
        cross, mag = self.spectral_features(x)
        feat = [cross.real.flatten(1), cross.imag.flatten(1)]
        if mag is not None:
            feat.append(mag.flatten(1))
        return self.mlp(torch.cat(feat, 1))

    # ------------------------------------------------------------------ sequences
    def _fit_clip(self, x):
        """repeat a sequence shorter than clip_len (as the training sampler does)"""
        L = x.size(-1)
        if L >= self.clip_len:
            return x
        reps = -(-self.clip_len // L)
        return x.repeat(1, 1, reps)[..., :self.clip_len]

    def _forward_seq(self, x):
        """x [n, C, L] -> [n, out_dim, 1]"""
        n, C, L = x.shape
        clip = self._fit_clip(x)
        L2 = clip.size(-1)
        if L2 == self.clip_len:
            z = self._embed(clip)
        else:                                                                # windows, z averaged
            if self.training:
                raise ValueError('phase_coupling: training clips must have clip_len = {} frames, got {}'
                                 .format(self.clip_len, L2))
            starts = list(range(0, L2 - self.clip_len + 1, self.clip_stride))
            if starts[-1] != L2 - self.clip_len:
                starts.append(L2 - self.clip_len)                            # cover the tail
            clips = torch.stack([clip[:, :, s:s + self.clip_len] for s in starts], 1)   # [n, w, C, clip]
            z = self._embed(clips.reshape(n * len(starts), C, self.clip_len))
            z = z.view(n, len(starts), -1).mean(1)
        if self.set_skip:
            z = torch.cat([x.max(-1)[0].to(z.dtype), z], 1)
        return z.unsqueeze(-1)

    def forward(self, x, seqL=None):
        """
        x:    [n, C, s] frame features along time
        seqL: None (fixed-length training batch) or [1, k] lengths of k sequences concatenated along s
        out:  [n or k, out_dim, 1]
        """
        if seqL is None:
            return self._forward_seq(x)
        outs, start = [], 0
        for L in seqL[0].data.cpu().numpy().tolist():
            outs.append(self._forward_seq(x[:, :, start:start + L]))
            start += L
        return torch.cat(outs, 0)

    # ------------------------------------------------------------------ report
    @torch.no_grad()
    def report(self):
        """
        Importance of the input features for the MLP: L2 norm of the first Linear's weights (times the input
        LayerNorm scale) for every input feature, summed over the groups below and normalised (max = 1).
        A heuristic for which part pairs / frequencies the model reads, not an attribution.
        """
        ln, fc = self.mlp[0], self.mlp[1]
        w = (fc.weight.float() * ln.weight.float().unsqueeze(0)).norm(dim=0)    # [in_dim]
        n_pair, F = self.pair_i.numel(), self.F
        cross = w[:self.cross_dim].view(2, n_pair, -1, F)                        # [Re/Im, pairs, n_sig, F]
        names = part_names(self.P)
        f = lambda v: '{:.4f}'.format(v)

        def matrix(vals):
            M = torch.zeros(self.P, self.P)
            M[self.pair_i.cpu(), self.pair_j.cpu()] = vals
            M = M + M.t()
            return M / M.max().clamp(min=1e-12)

        lines = ['Phase coupling (importance = norm of the first MLP layer weights, max = 1):',
                 '  part order: [{}]'.format(', '.join(names)),
                 '  pairs: {}, signals per part: {}, frequency bins: 1..{} (bin f = f cycles per {} frames)'.format(
                     self.pairs, self.k, F, self.clip_len)]
        for title, vals in (('Re (in phase / anti-phase)', cross[0].sum((1, 2))),
                            ('Im (lead / lag)', cross[1].sum((1, 2))),
                            ('Re + Im', cross.sum((0, 2, 3)))):
            rows = ',\n'.join('    [' + ', '.join(f(v) for v in row) + ']' for row in matrix(vals.cpu()).tolist())
            lines += ['  pair importance, {} = ['.format(title) + '\n' + rows + '\n  ]']
        freq = cross.sum((0, 1, 2))
        lines += ['  frequency importance (bins 1..{}): [{}]'.format(F, ', '.join(f(v) for v in (freq / freq.max()).tolist()))]
        re, im = cross[0].sum(), cross[1].sum()
        lines += ['  Re : Im share: {} : {}'.format(f(re / (re + im)), f(im / (re + im)))]
        if self.spec_dim:
            spec = w[self.cross_dim:].view(self.P, -1).sum(1)
            lines += ['  part magnitude spectrum importance: [{}]'.format(
                ', '.join('{}: {}'.format(n, f(v)) for n, v in zip(names, (spec / spec.max()).tolist())))]
        cr, sp = w[:self.cross_dim].sum(), w[self.cross_dim:].sum()
        lines += ['  cross-spectrum : magnitude spectrum share: {} : {}'.format(f(cr / (cr + sp)), f(sp / (cr + sp)))]
        return lines
