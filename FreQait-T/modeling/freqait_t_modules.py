"""
Building blocks of FreQait-T (configs/freqait_t/freqait_t_Gait3D.yaml).

Spatial path (= the FreQait 67% model, fixed; the ablations that chose it are summarised in the config):
  unnorm EFD [N, P, H, 4] --efd_normalize (pyefd, in the model)--> EFDEncoder (dilated CNN) -> [N, P, D]
  keypoints  [N, 17, 3]   --SkeletonParser (image mode)--> PartGCNEncoder              -> [N, P, D]
  AttentionFusion -> PartTransformer (CLS) -> [N, C]  -> max over frames (SetPooling)   -> [n, C]
Temporal path (time branch, optional):
  unnorm EFD (low harmonics) and / or keypoint node features -> TimeEmbedding [N, P, Dt]
  -> clip windows -> temporal model (transformer | glgait | p_dtfpnet) -> [n, out_dim]
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fre_modules import HarmonicSelfAttention, HarmonicAttentionPooling, PartAttentionPooling
from .p_dtfpnet import PDTFPNet

TransformerBlock = HarmonicSelfAttention          # pre-norm MHA + FFN block [N, L, D]

# ---------------------------------------------------------------------------
# Parts (EFD-Analysis/configs/fineefd.yaml order):
#   0 full_body, 1 head, 2 torso, 3 left_arm, 4 right_arm, 5 left_leg, 6 right_leg, 7 dress
# COCO-17: 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips,
#          13/14 knees, 15/16 ankles.   Virtual: 17 neck, 18 mid-hip.
# ---------------------------------------------------------------------------
NUM_JOINTS = 19
COCO_FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # left <-> right
EFD_FLIP_PERM = [0, 1, 2, 4, 3, 6, 5, 7]                                      # arms, legs swapped
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),             # face
    (0, 17), (17, 5), (17, 6),                  # nose - neck - shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),            # arms
    (17, 18), (18, 11), (18, 12),               # spine, mid-hip - hips
    (11, 13), (13, 15), (12, 14), (14, 16),     # legs
]


# =============================================================================
# EFD: in-model normalization and left-right flip
# =============================================================================
def efd_normalize(coeffs, eps=1e-8):
    """
    pyefd.normalize_efd (pyefd 1.7 / 1.8, size_invariant=True) in torch, for every [H, 4] block:
      1. phase: rotate harmonic n by n * theta_1 (start point at the major axis of the 1st harmonic)
      2. rotation: rotate by -psi_1 (psi_1 in [0, pi)) so the 1st major axis is along x
      3. counter-clockwise orientation (b, d of every harmonic negated if needed)
      4. size: divide by |a_1|
    coeffs [..., H, 4] (a, b, c, d) unnormalized (start-point aligned, divided by the body height: the data
    of EFD-Analysis with normalize: false) -> the same values as EFD-Analysis with normalize: true.
    Missing parts (all-zero) stay zero. fp32, no parameters.
    """
    dtype = coeffs.dtype
    c = coeffs.float()
    H = c.shape[-2]
    a1, b1, c1, d1 = c[..., 0, 0], c[..., 0, 1], c[..., 0, 2], c[..., 0, 3]
    theta = 0.5 * torch.atan2(2 * (a1 * b1 + c1 * d1), a1 ** 2 - b1 ** 2 + c1 ** 2 - d1 ** 2)
    ang = theta.unsqueeze(-1) * torch.arange(1, H + 1, device=c.device, dtype=c.dtype)      # [..., H]
    cos, sin = torch.cos(ang), torch.sin(ang)
    rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)    # [..., H, 2, 2]
    m = torch.matmul(c.reshape(*c.shape[:-1], 2, 2), rot)                                  # [..., H, 2, 2]
    psi = torch.atan2(m[..., 0, 1, 0], m[..., 0, 0, 0])
    psi = torch.where(psi < 0, psi + math.pi, psi)
    cp, sp = torch.cos(psi), torch.sin(psi)
    prot = torch.stack([torch.stack([cp, sp], -1), torch.stack([-sp, cp], -1)], -2)       # [..., 2, 2]
    m = torch.matmul(prot.unsqueeze(-3), m)
    out = m.reshape(*c.shape)
    det = out[..., 0, 0] * out[..., 0, 3] - out[..., 0, 1] * out[..., 0, 2]
    sign = torch.where(det < 0, -1., 1.).to(out.dtype)
    out = out * torch.stack([torch.ones_like(sign), sign, torch.ones_like(sign), sign], -1).unsqueeze(-2)
    size = out[..., 0, 0].abs()
    valid = size > eps
    out = torch.where(valid.unsqueeze(-1).unsqueeze(-1), out / size.clamp(min=eps).unsqueeze(-1).unsqueeze(-1),
                      torch.zeros_like(out))
    return out.to(dtype)


def efd_flip(efd):
    """
    Left-right mirror of unnormalized EFD [..., P, H, 4]: x -> -x, contour traversed in the original direction
    again (t -> -t), so (a, b, c, d) -> (-a, b, c, -d); the start-point alignment is kept. Left / right
    parts are swapped.
    """
    efd = efd * efd.new_tensor([-1., 1., 1., -1.])
    return efd[..., EFD_FLIP_PERM, :, :]


# =============================================================================
# Spatial path: EFD encoder (dilated CNN along the harmonic axis)
# =============================================================================
class DilatedConv1d(nn.Module):
    """Conv1d(cin, cout, 3, padding=d, dilation=d, bias=False) as one matrix product (fast with
    cudnn.deterministic, whose dilated-conv backward is very slow)."""

    def __init__(self, cin, cout, dilation=1):
        super().__init__()
        self.d = int(dilation)
        self.weight = nn.Parameter(torch.empty(cout, cin, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))             # nn.Conv1d default init

    def forward(self, x):
        """x [B, cin, L] -> [B, cout, L]"""
        L, d = x.shape[-1], self.d
        xp = F.pad(x, (d, d))
        taps = torch.stack([xp[..., k * d:k * d + L] for k in range(3)], -1)   # [B, cin, L, 3]
        return torch.einsum('bclk,ock->bol', taps, self.weight.to(x.dtype))


class EFDEncoder(nn.Module):
    """
    normalized EFD [N, P, H_all, 4] -> [N, P, D]
      first `harmonics` harmonics -> BatchNorm per (harmonic, coefficient) -> harmonic dropout (training)
      -> dilated 1D CNN along the harmonic axis (dilations [1, 2, 4, 8, 16]: every position sees all 32)
      -> + harmonic / part embeddings -> attention pooling over the harmonics.
    Missing parts (all-zero EFD) -> a learnable token per part.
    """

    def __init__(self, num_parts=8, harmonics=32, num_coeffs=4, dim=256, cnn_dilations=(1, 2, 4, 8, 16),
                 harmonic_drop_prob=0., harmonic_drop_keep_first=True):
        super().__init__()
        self.register_buffer('harmonic_index', torch.arange(harmonics), persistent=False)
        self.P, self.H, self.F, self.D = num_parts, harmonics, num_coeffs, dim
        self.harmonic_drop_prob, self.harmonic_drop_keep_first = harmonic_drop_prob, harmonic_drop_keep_first
        self.norm = nn.BatchNorm1d(harmonics * num_coeffs)
        self.missing_token = nn.Parameter(torch.zeros(num_parts, dim))
        dil = [int(d) for d in cnn_dilations]
        chans = [num_coeffs, 64] + [96] * (len(dil) - 2) + [dim]
        layers = []
        for d, cin, cout in zip(dil, chans[:-1], chans[1:]):
            layers += [DilatedConv1d(cin, cout, d), nn.BatchNorm1d(cout), nn.GELU()]
        self.cnn = nn.Sequential(*layers)
        self.harmonic_embedding = nn.Parameter(torch.randn(1, harmonics, dim) * 0.02)
        self.part_embedding = nn.Parameter(torch.randn(num_parts, 1, dim) * 0.02)
        self.pooling = HarmonicAttentionPooling(dim)

    def harmonic_dropout(self, x, n):
        """x [N*P, H, F]: the same harmonics are switched off in every frame of a sequence (per part)."""
        if not self.training or self.harmonic_drop_prob <= 0:
            return x
        NP = x.shape[0]
        s = NP // (n * self.P)
        keep = torch.rand(n, 1, self.P, self.H, device=x.device) >= self.harmonic_drop_prob
        keep = keep.expand(n, s, self.P, self.H).reshape(NP, self.H)
        if self.harmonic_drop_keep_first:
            keep[:, 0] = True
        return x * keep.unsqueeze(-1).to(x.dtype)

    def forward(self, efd, n):
        N, P, H_all, Co = efd.shape
        assert P == self.P and Co == self.F and H_all >= self.H, \
            'EFD shape {} incompatible with (P={}, H={}, Co={})'.format(tuple(efd.shape), self.P, self.H, self.F)
        x = efd[:, :, :self.H].reshape(N * P, self.H, Co)
        valid = x.abs().sum(dim=(1, 2)) > 0                               # [NP]
        x = self.norm(x.reshape(N * P, self.H * Co)).reshape(N * P, self.H, Co)
        x = self.harmonic_dropout(x, n)
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)                   # [NP, H, D]
        x = x + self.harmonic_embedding
        x = (x.view(N, P, self.H, self.D) + self.part_embedding).view(N * P, self.H, self.D)
        x = self.pooling(x).view(N, P, self.D)                            # [N, P, D]
        missing = self.missing_token.unsqueeze(0).expand(N, -1, -1).to(x.dtype)
        return torch.where(valid.view(N, P, 1), x, missing)


# =============================================================================
# Spatial path: skeleton (image-mode graph + part GCN)
# =============================================================================
def parse_part_cfg(parts):
    """-> list of (joints, edges) with edges as (a, b) positions inside the part."""
    out = []
    for i, part in enumerate(parts):
        if isinstance(part, dict):
            joints, topology, explicit = part.get('joints', 'all'), part.get('topology', 'chain'), part.get('edges')
        else:
            joints, topology, explicit = part, 'chain', None
        joints = list(range(NUM_JOINTS)) if joints == 'all' else [int(j) for j in joints]
        assert len(joints) > 0 and all(0 <= j < NUM_JOINTS for j in joints) and len(set(joints)) == len(joints), \
            'part {}: joints must be distinct, in [0, {})'.format(i, NUM_JOINTS)
        pos = {j: a for a, j in enumerate(joints)}
        if explicit is not None:
            edges = [(pos[u], pos[v]) for u, v in explicit]
        elif topology == 'chain':
            edges = [(a, a + 1) for a in range(len(joints) - 1)]
        elif topology == 'skeleton':
            edges = [(pos[u], pos[v]) for u, v in SKELETON_EDGES if u in pos and v in pos]
        else:
            raise ValueError("part {}: topology must be 'chain' or 'skeleton'".format(i))
        out.append((joints, edges))
    return out


class SkeletonParser(nn.Module):
    """
    keypoints [N, 17, 3] -> joint nodes of all parts p_xy [N, V, 2], p_conf [N, V], graph [N, V, V]
      + virtual joints 17 neck / 18 mid-hip (mean of the source joints; conf 0 if a source is unreliable)
      + center (mid-hip) and scale (body height) normalization
      + image-mode graph (SkeletonGait++ heatmap convention): A = bones + alpha_part * Gaussian of the joint
        distance on a canvas_height px body (sigma edge_sigma) x conf_i conf_j, alpha learned per part
      augmentation (training): frame drop, joint drop, coordinate noise, left-right flip (flip argument)
    """

    def __init__(self, parts, conf_thresh=0.1, edge_sigma=8.0, canvas_height=128.0, edge_alpha=1.0,
                 frame_drop_prob=0., joint_drop_prob=0., joint_noise_std=0.):
        super().__init__()
        self.frame_drop_prob, self.joint_drop_prob, self.joint_noise_std = frame_drop_prob, joint_drop_prob, joint_noise_std
        parsed = parse_part_cfg(parts)
        self.P = len(parsed)
        self.part_sizes = [len(j) for j, _ in parsed]
        self.V = sum(self.part_sizes)
        self.conf_thresh, self.edge_sigma, self.canvas_height = conf_thresh, edge_sigma, canvas_height
        self.register_buffer('virtual_src', torch.tensor([[5, 6], [11, 12]]), persistent=False)
        index, part_of_node, A = [], [], torch.eye(self.V)
        offset = 0
        for p, (joints, edges) in enumerate(parsed):
            index += joints
            part_of_node += [p] * len(joints)
            for a, b in edges:
                A[offset + a, offset + b] = A[offset + b, offset + a] = 1.
            offset += len(joints)
        part_of_node = torch.tensor(part_of_node, dtype=torch.long)
        same_part = (part_of_node[:, None] == part_of_node[None, :]).float()
        self.register_buffer('joint_index', torch.tensor(index, dtype=torch.long), persistent=False)
        self.register_buffer('part_of_node', part_of_node, persistent=False)
        self.register_buffer('topology', A, persistent=False)
        self.register_buffer('gauss_mask', same_part * (1. - torch.eye(self.V)), persistent=False)
        self.alpha_raw = nn.Parameter(torch.full((self.P,), math.log(math.expm1(edge_alpha))))

    def alpha(self):
        return F.softplus(self.alpha_raw)

    @staticmethod
    def _sym_norm(A):
        d = A.sum(-1).clamp(min=1e-6).pow(-0.5)
        return d.unsqueeze(-1) * A * d.unsqueeze(-2)

    def forward(self, kpts, with_graph=True, flip=None):
        N, J, _ = kpts.shape
        if flip is not None:
            mirrored = kpts[:, COCO_FLIP_PERM] * kpts.new_tensor([-1., 1., 1.])
            kpts = torch.where(flip.view(N, 1, 1), mirrored, kpts)
        xy, conf = kpts[..., :2], kpts[..., 2].clamp(0, 1)
        if self.training and self.frame_drop_prob > 0:
            conf = conf * (torch.rand(N, 1, device=conf.device) >= self.frame_drop_prob).to(conf.dtype)
        if self.training and self.joint_drop_prob > 0:
            conf = conf * (torch.rand(N, J, device=conf.device) >= self.joint_drop_prob).to(conf.dtype)
        src = torch.cat([xy, conf.unsqueeze(-1)], -1)[:, self.virtual_src]            # [N, 2, 2, 3]
        virt = src.mean(2)
        v_conf = virt[..., 2] * (src[..., 2].min(-1)[0] >= self.conf_thresh).to(virt.dtype)
        xy = torch.cat([xy, virt[..., :2]], 1)                                        # [N, 19, 2]
        conf = torch.cat([conf, v_conf], 1)                                           # [N, 19]
        xy = xy - xy[:, 18:19]                                                        # center: mid-hip
        mask = conf[:, :J] > self.conf_thresh
        y = xy[:, :J, 1]
        big = torch.finfo(y.dtype).max
        height = torch.where(mask, y, torch.full_like(y, -big)).max(1)[0] - \
            torch.where(mask, y, torch.full_like(y, big)).min(1)[0]
        height = torch.where((mask.sum(1) >= 2) & (height > 1e-6), height, torch.ones_like(height))
        xy = xy / height.view(N, 1, 1)                                                # scale: body height
        if self.training and self.joint_noise_std > 0:
            xy = xy + torch.randn_like(xy) * self.joint_noise_std
        p_xy, p_conf = xy[:, self.joint_index], conf[:, self.joint_index]
        if not with_graph:
            return p_xy, p_conf, None
        d = torch.cdist(p_xy.float(), p_xy.float()) * self.canvas_height
        gauss = torch.exp(-d.pow(2) / (2 * self.edge_sigma ** 2)) * self.gauss_mask
        c = p_conf.float()
        gauss = gauss * c.unsqueeze(-1) * c.unsqueeze(-2)
        alpha = self.alpha()[self.part_of_node]
        A = self.topology.unsqueeze(0) + alpha.view(1, -1, 1) * gauss
        return p_xy, p_conf, self._sym_norm(A).to(kpts.dtype)


def joint_features(p_xy, p_conf, n, s, seqL=None):
    """(x c, y c, c) + velocity to the previous frame of the clip ((dx, dy) min(c_t, c_t-1)) -> [N, V, 5];
    the first frame of every sequence gets zero velocity."""
    c = p_conf.unsqueeze(-1).to(p_xy.dtype)
    xy = p_xy.view(n, s, *p_xy.shape[1:])
    cf = c.view(n, s, *c.shape[1:])
    vel = torch.zeros_like(xy)
    vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * torch.min(cf[:, 1:], cf[:, :-1])
    if seqL is not None:                     # no velocity across sequence boundaries
        starts = torch.cumsum(seqL[0].long(), 0)[:-1]
        vel[:, starts] = 0
    return torch.cat([p_xy * c, c, vel.view_as(p_xy)], -1)


class PartGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(in_channels, out_channels, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A):
        x = self.fc(torch.matmul(A, x))
        shape = x.shape
        x = self.bn(x.reshape(-1, shape[-1])).view(shape)
        return self.dropout(F.relu(x))


class PartGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.gcn1 = PartGraphConv(in_channels, out_channels, dropout)
        self.gcn2 = PartGraphConv(out_channels, out_channels, dropout)
        self.residual = nn.Identity() if in_channels == out_channels else nn.Linear(in_channels, out_channels)

    def forward(self, x, A):
        return F.relu(self.gcn2(self.gcn1(x, A), A) + self.residual(x))


class TemporalConvNet(nn.Module):
    """
    TCN inside the spatial path: residual non-causal dilated temporal convolutions on per-frame tokens.
    tokens [n*s, X, C] (X = parts or joints) -> same shape.  Per layer (dilation d):
        x + gamma * Dropout(Pointwise(GELU(BN(DepthwiseConv_t(x; kernel, dilation d)))))
    gamma (per channel) starts at 0: the block is the identity at initialisation (the network starts as the model
    without TCN).  Receptive field 1 + (kernel - 1) * sum(dilations) frames (kernel 3, [1, 2, 4]: 15 ~ one step).
    Test sequences concatenated along time (seqL) are convolved separately (no frames of the next sequence).
    """

    def __init__(self, channels, dilations=(1, 2, 4), kernel=3, pointwise=True, dropout=0.1):
        super().__init__()
        assert kernel % 2 == 1, 'tcn.kernel must be odd (non-causal, same length)'
        self.dw = nn.ModuleList([nn.Conv1d(channels, channels, kernel, padding=(kernel - 1) // 2 * d, dilation=d,
                                           groups=channels, bias=False) for d in dilations])
        self.bn = nn.ModuleList([nn.BatchNorm1d(channels) for _ in dilations])
        self.pw = nn.ModuleList([nn.Linear(channels, channels) if pointwise else nn.Identity() for _ in dilations])
        self.gamma = nn.ParameterList([nn.Parameter(torch.zeros(channels)) for _ in dilations])
        self.drop = nn.Dropout(dropout)
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def _run(self, x):
        """x [B, X, C, T] -> same"""
        B, X, C, T = x.shape
        h = x.reshape(B * X, C, T)
        for dw, bn, pw, g in zip(self.dw, self.bn, self.pw, self.gamma):
            y = F.gelu(bn(dw(h)))                                                  # [BX, C, T]
            y = self.drop(pw(y.transpose(1, 2))).transpose(1, 2)
            h = h + g.view(1, -1, 1).to(y.dtype) * y
        return h.view(B, X, C, T)

    def forward(self, tokens, n, s, seqL=None):
        X, C = tokens.shape[1:]
        x = tokens.view(n, s, X, C).permute(0, 2, 3, 1)                             # [n, X, C, s]
        if seqL is None:
            out = self._run(x)
        else:                                                                      # test: n = 1, sequences in time
            lengths = seqL[0].data.cpu().numpy().tolist()
            out = torch.cat([self._run(part) for part in torch.split(x, lengths, dim=-1)], -1)
        return out.permute(0, 3, 1, 2).reshape(n * s, X, C)


class PartGCNEncoder(nn.Module):
    """joint nodes [N, V, Cin] + graph -> 2 GCN blocks -> joint attention pooling inside every part -> [N, P, D]
    tcn (set by add_tcn): a TemporalConvNet on the joint nodes after each GCN block (ST-GCN style GCN -> TCN)"""

    def __init__(self, part_of_node, in_channels=5, hidden_dim=512, dim=256, dropout=0.1):
        super().__init__()
        part_of_node = torch.as_tensor(part_of_node, dtype=torch.long)
        self.P, self.V = int(part_of_node.max()) + 1, len(part_of_node)
        self.register_buffer('member', part_of_node[None, :] == torch.arange(self.P)[:, None], persistent=False)
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.joint_embedding = nn.Parameter(torch.randn(self.V, hidden_dim) * 0.02)
        self.gcn1 = PartGCNBlock(hidden_dim, hidden_dim, dropout)
        self.gcn2 = PartGCNBlock(hidden_dim, dim, dropout)
        self.joint_pool = PartAttentionPooling(dim)
        self.tcn = None

    def add_tcn(self, **cfg):
        """built after the rest of the model: the initialisation of the other modules does not change"""
        self.tcn = nn.ModuleList([TemporalConvNet(self.gcn1.gcn2.fc.out_features, **cfg),
                                  TemporalConvNet(self.gcn2.gcn2.fc.out_features, **cfg)])

    def forward(self, nodes, A, conf, n=None, s=None, seqL=None):
        x = self.input_proj(nodes) + self.joint_embedding
        x = self.gcn1(x, A)
        if self.tcn is not None:
            x = self.tcn[0](x, n, s, seqL)
        x = self.gcn2(x, A)                                                            # [N, V, D]
        if self.tcn is not None:
            x = self.tcn[1](x, n, s, seqL)
        scores = self.joint_pool.attention(x).squeeze(-1)
        scores = scores + torch.log(conf.float().clamp(min=1e-6)).to(scores.dtype)
        scores = scores.unsqueeze(1).masked_fill(~self.member, float('-inf'))          # [N, P, V]
        return torch.einsum('npv,nvd->npd', torch.softmax(scores, dim=-1), x)          # [N, P, D]


# =============================================================================
# Spatial path: fusion, part transformer, set pooling
# =============================================================================
class AttentionFusion(nn.Module):
    """SkeletonGait++ attention fusion per part: softmax weights of the 2 modalities per channel."""

    def __init__(self, dim=256, squeeze_ratio=4, dropout=0.1):
        super().__init__()
        hidden = max(dim // squeeze_ratio, 1)
        self.attention = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim * 2),
        )

    def forward(self, efd_feat, skel_feat):
        N, P, D = efd_feat.shape
        w = F.softmax(self.attention(torch.cat([efd_feat, skel_feat], -1)).view(N, P, 2, D), dim=2)
        return efd_feat * w[:, :, 0] + skel_feat * w[:, :, 1]


class PartTransformer(nn.Module):
    """[N, P, D] part tokens + CLS -> transformer -> CLS -> Linear(D -> C) -> LayerNorm -> [N, C]"""

    def __init__(self, num_parts=8, dim=256, out_dim=1024, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        self.out_dim = out_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_parts + 1, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, num_heads, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        N = x.size(0)
        x = torch.cat([self.cls_token.expand(N, -1, -1).to(x.dtype), x], 1) + self.pos_embedding
        x = self.norm(self.blocks(x))
        return self.out_norm(self.proj(x[:, 0]))


class SetPooling(nn.Module):
    """frame features [n, C, s] -> max over the frames of every sequence -> [n', C, 1]"""

    def __init__(self, num_nodes):
        super().__init__()
        self.out_dim = num_nodes

    def forward(self, x, seqL=None):
        if seqL is None:
            return x.max(-1)[0].unsqueeze(-1)
        outs, start = [], 0
        for L in seqL[0].data.cpu().numpy().tolist():
            outs.append(x[:, :, start:start + L].max(-1)[0].unsqueeze(-1))
            start += L
        return torch.cat(outs, 0)


# =============================================================================
# Temporal path (time branch)
# =============================================================================
class TimeEmbedding(nn.Module):
    """
    Per frame and part, the motion-carrying raw signals -> [N, P, Dt]
      skeleton: node features of the part's joints (x c, y c, c, velocity; flattened) -> Linear per part
      efd     : unnormalized EFD of the first `efd_harmonics` harmonics (orientation / size / shape of the part;
                not normalized, so the part's rotation and size stay in) -> BatchNorm -> Linear per part,
                missing parts -> learnable token
      both    : token_fusion
                  sum    : skeleton Linear + EFD Linear (= one Linear on the concatenation) -> LayerNorm
                  concat : each modality -> Linear to Dt/2 -> its own LayerNorm, concatenated
                           (the two halves keep the same scale; mixing is left to the temporal model)
    then GELU.
    """

    def __init__(self, source, num_parts, part_sizes, dim, node_channels=5, efd_harmonics=4, num_coeffs=4,
                 token_fusion='sum'):
        super().__init__()
        assert source in ('skeleton', 'efd', 'both'), "temporal.input must be 'skeleton', 'efd' or 'both'"
        assert token_fusion in ('sum', 'concat'), "temporal.token_fusion must be 'sum' or 'concat'"
        self.source, self.P, self.part_sizes, self.K = source, num_parts, list(part_sizes), efd_harmonics
        self.concat = source == 'both' and token_fusion == 'concat'
        if self.concat:
            assert dim % 2 == 0, 'temporal.token_dim must be even for token_fusion concat'
        d = dim // 2 if self.concat else dim
        if source in ('skeleton', 'both'):
            self.skel_proj = nn.ModuleList([nn.Linear(v * node_channels, d) for v in self.part_sizes])
        if source in ('efd', 'both'):
            self.efd_norm = nn.BatchNorm1d(num_parts * efd_harmonics * num_coeffs)
            self.efd_proj = nn.ModuleList([nn.Linear(efd_harmonics * num_coeffs, d) for _ in range(num_parts)])
            self.missing_token = nn.Parameter(torch.zeros(num_parts, d))
        if self.concat:
            self.skel_ln, self.efd_ln = nn.LayerNorm(d), nn.LayerNorm(d)
            self.out = nn.GELU()
        else:
            self.out = nn.Sequential(nn.LayerNorm(dim), nn.GELU())

    def forward(self, nodes=None, efd=None):
        """nodes [N, V, Cn] (parts concatenated, SkeletonParser order); efd [N, P, H, 4] unnormalized"""
        hs = []
        if self.source in ('skeleton', 'both'):
            chunks = torch.split(nodes, self.part_sizes, dim=1)
            hs.append(torch.stack([proj(ch.flatten(1)) for proj, ch in zip(self.skel_proj, chunks)], 1))
        if self.source in ('efd', 'both'):
            N = efd.shape[0]
            assert efd.shape[2] >= self.K, 'temporal.efd_harmonics ({}) > harmonics in the data ({})'.format(
                self.K, efd.shape[2])
            x = efd[:, :, :self.K].reshape(N, self.P, -1)                                  # [N, P, K*4]
            valid = x.abs().sum(-1) > 0
            x = self.efd_norm(x.reshape(N, -1)).view(N, self.P, -1)
            e = torch.stack([proj(x[:, p]) for p, proj in enumerate(self.efd_proj)], 1)    # [N, P, d]
            hs.append(torch.where(valid.unsqueeze(-1), e, self.missing_token.unsqueeze(0).to(e.dtype)))
        if self.concat:
            return self.out(torch.cat([self.skel_ln(hs[0]), self.efd_ln(hs[1])], -1))
        return self.out(sum(hs))


class HybridTemporalTransformer(nn.Module):
    """
    HybridGait CA-STT style: per frame a spatial transformer over the P part tokens, flattened -> Linear -> d,
    then a temporal transformer over the frames, then mean + max over time.
    (HybridGait: 3 + 3 post-norm nn.TransformerEncoder layers, joint tokens, no temporal position embedding;
    pos_embed true adds a learned one so the frame order can be used.)
    x [B, T, P, Dt] -> [B, d]
    """

    def __init__(self, num_parts, in_dim, clip_len, dim=256, spatial_layers=3, temporal_layers=3,
                 spatial_heads=4, temporal_heads=8, ffn_dim=1024, dropout=0.1, pos_embed=True):
        super().__init__()
        self.part_embedding = nn.Parameter(torch.randn(1, num_parts, in_dim) * 0.02)
        self.spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            in_dim, spatial_heads, ffn_dim, dropout, batch_first=True), spatial_layers)
        self.frame_proj = nn.Linear(num_parts * in_dim, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, clip_len, dim) * 0.02) if pos_embed else None
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            dim, temporal_heads, ffn_dim, dropout, batch_first=True), temporal_layers)
        self.out_dim = dim

    def forward(self, x):
        B, T, P, Dt = x.shape
        h = self.spatial(x.reshape(B * T, P, Dt) + self.part_embedding.to(x.dtype))
        h = self.frame_proj(h.reshape(B, T, P * Dt))                                       # [B, T, d]
        if self.pos_embedding is not None:
            h = h + self.pos_embedding[:, :T].to(h.dtype)
        h = self.temporal(h)
        return h.mean(1) + h.max(1)[0]


class _ChunkAttention(nn.Module):
    """GLGait Attention: pre-norm multi-head self-attention over the frames of a chunk.  x [B', t1, c]"""

    def __init__(self, dim, heads=4, dim_head=64):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.scale = heads, dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim)

    def forward(self, x):
        B, n, _ = x.shape
        qkv = self.to_qkv(self.norm(x)).view(B, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                                                   # [B, h, n, dh]
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, -1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, n, -1)
        return self.to_out(out)


class GLBlock(nn.Module):
    """
    GLGait BasicBlock2D_trans3 on part features [B, c, T, P] (the image grid h x w of GLGait -> the P parts;
    its 3x3 spatial convolutions -> 1x1, because the parts are not a spatial grid):
      spatial 1x1 -> (1x1, then pseudo-global temporal attention: the clip split into `chunks` segments,
      self-attention over the frames of each segment per part, residual) -> temporal conv k3 -> FC, residual
      -> 1x1 -> + spatial branch -> spatial 1x1 -> + block input
    """

    def __init__(self, cin, cout, chunks=3, heads=4, dim_head=64):
        super().__init__()
        self.pt = chunks
        bnrelu = lambda c: [nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
        self.conv1 = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), *bnrelu(cout))
        self.conv11 = nn.Sequential(nn.Conv2d(cout, cout, 1, bias=False), *bnrelu(cout))
        self.attn = _ChunkAttention(cout, heads, dim_head)
        self.conv12 = nn.Sequential(nn.Conv2d(cout, cout, (3, 1), padding=(1, 0), bias=False), *bnrelu(cout))
        self.fc = nn.Linear(cout, cout)
        self.conv13 = nn.Sequential(nn.Conv2d(cout, cout, 1, bias=False), *bnrelu(cout))
        self.conv3 = nn.Sequential(nn.Conv2d(cout, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.down = None if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        B, _, T, P = x.shape
        out1 = self.conv1(x)
        h = self.conv11(out1)
        c, t1 = h.shape[1], T // self.pt
        tok = h.view(B, c, self.pt, t1, P).permute(0, 2, 4, 3, 1).reshape(B * self.pt * P, t1, c)
        tok = tok + self.attn(tok)
        h0 = tok.view(B, self.pt, P, t1, c).permute(0, 4, 1, 3, 2).reshape(B, c, T, P)
        h = self.fc(self.conv12(h0).permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + h0
        out = F.relu(self.conv13(h) + out1)
        out = self.conv3(out)
        return F.relu(out + (x if self.down is None else self.down(x)))


class GLTemporal(nn.Module):
    """GLGait-style temporal model: `num_blocks` GLBlocks, then max over time per part (GLGait TP)
    -> parts concatenated.  x [B, T, P, Dt] -> [B, P * dim]"""

    def __init__(self, num_parts, in_dim, dim=128, num_blocks=2, chunks=3, heads=4, dim_head=64):
        super().__init__()
        self.blocks = nn.Sequential(*[GLBlock(in_dim if i == 0 else dim, dim, chunks, heads, dim_head)
                                      for i in range(num_blocks)])
        self.chunks = chunks
        self.out_dim = num_parts * dim

    def forward(self, x):
        assert x.shape[1] % self.chunks == 0, 'glgait: clip_len must be divisible by chunks ({})'.format(self.chunks)
        h = self.blocks(x.permute(0, 3, 1, 2))                                             # [B, dim, T, P]
        return h.max(2)[0].transpose(1, 2).flatten(1)                                      # [B, P * dim]


class PDTFPTemporal(nn.Module):
    """P-DTFPNet (FreQait temporal.type p_dtfpnet) with the P parts as graph nodes.  x [B, T, P, Dt] -> [B, P * out]"""

    def __init__(self, num_parts, token_dim, **cfg):
        super().__init__()
        cfg = dict(cfg)                    # cfg in_dim / hidden_dim / out_dim: widths of the P-DTFPNet stages
        cfg.pop('clip_len', None)
        cfg.pop('clip_stride', None)
        self.net = PDTFPNet(num_nodes=num_parts * token_dim, num_parts=num_parts, head_part=False,
                            clip_len=None, **cfg)                                          # windows: TimeBranch
        self.groups = cfg.get('groups', 2)
        self.out_dim = self.net.out_dim

    def forward(self, x):
        assert x.shape[1] % self.groups == 0, 'p_dtfpnet: clip_len must be divisible by groups ({})'.format(self.groups)
        B, T, P, Dt = x.shape
        return self.net(x.permute(0, 2, 3, 1).reshape(B, P * Dt, T)).flatten(1)            # part-major channels

    def report(self):
        return self.net.report()


class TimeBranch(nn.Module):
    """
    frame tokens [n*s, P, Dt] -> temporal model on clip_len-frame clips -> Linear -> LayerNorm -> [n', out_dim]
    training: the sampled clip (s = clip_len).  test: every sequence is cut into clip_len windows (step
    clip_stride, the tail covered) whose outputs are averaged; shorter sequences are repeated to clip_len
    (as the training sampler does).
    """

    def __init__(self, model, num_parts, in_dim, clip_len, clip_stride, out_dim=256, cfg=None):
        super().__init__()
        cfg = dict(cfg or {})
        self.clip_len, self.clip_stride = clip_len, clip_stride or max(clip_len // 2, 1)
        if model == 'transformer':
            self.model = HybridTemporalTransformer(num_parts, in_dim, clip_len, **cfg)
        elif model == 'glgait':
            self.model = GLTemporal(num_parts, in_dim, **cfg)
        elif model == 'p_dtfpnet':
            self.model = PDTFPTemporal(num_parts, in_dim, **cfg)
        else:
            raise ValueError("temporal.model must be 'transformer', 'glgait' or 'p_dtfpnet'")
        self.proj = nn.Sequential(nn.Linear(self.model.out_dim, out_dim), nn.LayerNorm(out_dim))
        self.out_dim = out_dim

    def _clips(self, x):
        """one sequence [1, L, P, Dt] -> windows [k, clip_len, P, Dt]"""
        L, C = x.shape[1], self.clip_len
        if L < C:
            x = x.repeat(1, -(-C // L), 1, 1)[:, :C]
            L = C
        starts = list(range(0, L - C + 1, self.clip_stride))
        if starts[-1] != L - C:
            starts.append(L - C)
        return torch.cat([x[:, s:s + C] for s in starts], 0)

    def forward(self, tokens, n, s, seqL=None):
        x = tokens.view(n, s, *tokens.shape[1:])                                           # [n, s, P, Dt]
        if self.training:
            assert s == self.clip_len, 'time branch: training clips must have clip_len = {} frames, got {}'.format(
                self.clip_len, s)
            return self.proj(self.model(x))
        lengths = [s] * n if seqL is None else seqL[0].data.cpu().numpy().tolist()
        seqs = [x[i:i + 1] for i in range(n)] if seqL is None else \
            torch.split(x, lengths, dim=1) if n == 1 else None
        assert seqs is not None, 'time branch: concatenated test sequences need n = 1'
        outs = []
        for seq in seqs:
            clips = self._clips(seq)
            outs.append(self.proj(self.model(clips)).mean(0, keepdim=True))
        return torch.cat(outs, 0)

    def report(self):
        return self.model.report() if hasattr(self.model, 'report') else []
