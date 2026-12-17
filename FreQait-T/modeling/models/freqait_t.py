import torch

from ..base_model import BaseModel
from ..modules import SeparateFCs, SeparateBNNecks
from ..freqait_t_modules import (efd_normalize, efd_flip, EFDEncoder, SkeletonParser, joint_features, PartGCNEncoder,
                                 AttentionFusion, PartTransformer, SetPooling, TimeEmbedding, TimeBranch)
from ..p_dtfpnet import part_names
from utils import is_dict

TEMPORAL_AUX_KEY = 'temporal_triplet'       # loss_cfg log_prefix of the time-branch triplet loss


class FreQaitT(BaseModel):
    """
    FreQait-T: the FreQait 67% model (spatial path, fixed) + an optional time branch.

    inputs: unnormalized EFD [n, s, P, H, 4] (EFD-Analysis normalize: false), keypoints [n, s, 17, 3]
    augmentation.flip_prob: left-right mirror of a whole sequence, both modalities (training)

    spatial path (per frame, then max over frames):
        efd_normalize -> EFDEncoder ┐
        SkeletonParser -> GCN ──────┴ AttentionFusion -> PartTransformer (CLS) -> [n, s, C] -> max -> [n, C]
    time branch (temporal.enable):
        raw signals (temporal.input: skeleton | efd | both) -> TimeEmbedding [n, s, P, Dt]
        -> temporal.model (transformer | glgait | p_dtfpnet) on clip_len clips -> [n, out_dim]
    head: [C (+ out_dim)] -> SeparateFCs -> embedding (triplet) -> BNNeck -> CE
          time branch only: SeparateFCs -> embedding (temporal_triplet loss, training only)
    """

    def build_network(self, model_cfg):
        P = model_cfg.get('num_parts', 8)
        D = model_cfg.get('dim', 256)
        efd_cfg = model_cfg.get('efd', {})
        skl_cfg = model_cfg.get('skeleton', {})
        aug = model_cfg.get('augmentation', {}) or {}
        agg_cfg = model_cfg.get('part_aggregation', {})
        tmp_cfg = model_cfg.get('temporal', {}) or {}
        head_cfg = model_cfg.get('head', {})

        # clip length: the training clip of the whole model (spatial path and time branch)
        sampler = self.cfgs['trainer_cfg']['sampler']
        if model_cfg.get('clip_len'):
            sampler['frames_num_fixed'] = int(model_cfg['clip_len'])
        self.clip_len = int(sampler.get('frames_num_fixed', 30))
        self.flip_prob = aug.get('flip_prob', 0.)
        self.modality_drop_prob = aug.get('modality_drop_prob', 0.)

        # ---------------- spatial path (construction order = FreQait 67%: same initialisation) ----------------
        self.efd_encoder = EFDEncoder(
            num_parts=P, harmonics=efd_cfg.get('harmonics', 32), num_coeffs=efd_cfg.get('num_coeffs', 4), dim=D,
            cnn_dilations=efd_cfg.get('cnn_dilations', [1, 2, 4, 8, 16]),
            harmonic_drop_prob=aug.get('harmonic_drop_prob', 0.),
            harmonic_drop_keep_first=aug.get('harmonic_drop_keep_first', True))
        self.skeleton_parser = SkeletonParser(
            parts=skl_cfg['parts'], conf_thresh=skl_cfg.get('conf_thresh', 0.1),
            edge_sigma=skl_cfg.get('edge_sigma', 8.0), canvas_height=skl_cfg.get('canvas_height', 128.0),
            edge_alpha=skl_cfg.get('edge_alpha', 1.0), frame_drop_prob=aug.get('frame_drop_prob', 0.),
            joint_drop_prob=aug.get('joint_drop_prob', 0.), joint_noise_std=aug.get('joint_noise_std', 0.))
        if self.skeleton_parser.P != P:
            raise ValueError('model_cfg.skeleton.parts must have num_parts ({}) joint groups'.format(P))
        self.skeleton_encoder = PartGCNEncoder(
            part_of_node=self.skeleton_parser.part_of_node.tolist(), in_channels=5,
            hidden_dim=skl_cfg.get('hidden_dim', 512), dim=D, dropout=skl_cfg.get('dropout', 0.1))
        self.fusion = AttentionFusion(D, **model_cfg.get('fusion', {}))
        self.part_aggregation = PartTransformer(num_parts=P, dim=D, out_dim=agg_cfg.get('out_dim', 1024),
                                                **agg_cfg.get('transformer', {}))
        C = self.part_aggregation.out_dim
        self.set_pooling = SetPooling(C)

        # ---------------- time branch (sizes needed by the head) ----------------
        self.use_temporal = bool(tmp_cfg.get('enable', False))
        T_out = tmp_cfg.get('out_dim', 256) if self.use_temporal else 0

        # ---------------- head ----------------
        embed_dim = head_cfg.get('embed_dim', 256)
        self.FCs = SeparateFCs(1, C + T_out, embed_dim)
        loss_cfgs = self._loss_cfgs()
        prefix = {}
        for c in loss_cfgs:
            if c['log_prefix'] != TEMPORAL_AUX_KEY:
                prefix.setdefault(c['type'], c['log_prefix'])
        self.triplet_key = prefix.get('TripletLoss', 'triplet')
        self.ce_key = prefix.get('CrossEntropyLoss')
        self.BNNecks = SeparateBNNecks(1, embed_dim, class_num=model_cfg['SeparateBNNecks']['class_num']) \
            if self.ce_key else None

        # ---------------- time branch (built last: the spatial path initialisation does not change) ----------------
        self.time_embedding = self.time_branch = self.temporal_fcs = None
        if self.use_temporal:
            Dt = tmp_cfg.get('token_dim', 64)
            self.time_source = tmp_cfg.get('input', 'both')
            self.time_embedding = TimeEmbedding(self.time_source, P, self.skeleton_parser.part_sizes, Dt,
                                                efd_harmonics=tmp_cfg.get('efd_harmonics', 4),
                                                num_coeffs=efd_cfg.get('num_coeffs', 4))
            model = tmp_cfg.get('model', 'transformer')
            self.time_branch = TimeBranch(model, P, Dt, self.clip_len, tmp_cfg.get('clip_stride'), T_out,
                                          tmp_cfg.get(model, {}))
            if tmp_cfg.get('aux_loss', True):
                if TEMPORAL_AUX_KEY not in [c['log_prefix'] for c in loss_cfgs]:
                    raise ValueError("temporal.aux_loss needs a TripletLoss with log_prefix '{}' in loss_cfg"
                                     .format(TEMPORAL_AUX_KEY))
                self.temporal_fcs = SeparateFCs(1, T_out, embed_dim)
        if hasattr(self, 'msg_mgr'):
            self.msg_mgr.log_info('Clip length {} frames; time branch {}'.format(
                self.clip_len, '{} / input {}'.format(tmp_cfg.get('model', 'transformer'), self.time_source)
                if self.use_temporal else 'off (max pooling only)'))

    def _loss_cfgs(self):
        loss_cfgs = self.cfgs.get('loss_cfg', [])
        return [loss_cfgs] if is_dict(loss_cfgs) else list(loss_cfgs)

    def init_parameters(self):
        pass        # PyTorch default initialisation (as FreQait; DTFPNet relies on it)

    @torch.no_grad()
    def learned_weights_report(self):
        lines = ['Learned weights (iteration {})'.format(self.iteration), '']
        alpha = self.skeleton_parser.alpha().float().cpu().tolist()
        lines.append('Skeleton alpha (learned):')
        lines += ['  {}: {:.4f}'.format(n, a) for n, a in zip(part_names(len(alpha)), alpha)]
        if self.time_branch is not None:
            lines += [''] + self.time_branch.report()
        return '\n'.join(lines) + '\n'

    def modality_dropout(self, efd_feat, skl_feat, n, s):
        """training only: per sequence, the EFD or the skeleton features are zeroed (each with prob p/2)."""
        if not self.training or self.modality_drop_prob <= 0:
            return efd_feat, skl_feat
        r = torch.rand(n, device=efd_feat.device)
        keep_efd = (r >= self.modality_drop_prob / 2).to(efd_feat.dtype)
        keep_skl = ((r < self.modality_drop_prob / 2) | (r >= self.modality_drop_prob)).to(skl_feat.dtype)
        efd_feat = (efd_feat.view(n, s, *efd_feat.shape[1:]) * keep_efd.view(n, 1, 1, 1)).view_as(efd_feat)
        skl_feat = (skl_feat.view(n, s, *skl_feat.shape[1:]) * keep_skl.view(n, 1, 1, 1)).view_as(skl_feat)
        return efd_feat, skl_feat

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs
        efd, pose = ipts[0], ipts[1]                              # efd: unnormalized
        n, s = efd.shape[:2]
        assert pose.shape[:2] == (n, s), 'EFD and keypoint sequences must have the same length'

        # ---------- left-right flip (training, per sequence, both modalities) ----------
        flip = None
        if self.training and self.flip_prob > 0:
            f = torch.rand(n, device=efd.device) < self.flip_prob
            efd = torch.where(f.view(n, 1, 1, 1, 1), efd_flip(efd), efd)
            flip = f.repeat_interleave(s)

        # ---------- spatial path (same order of random draws as FreQait: EFD, then skeleton) ----------
        efd_raw = efd.reshape(n * s, *efd.shape[2:])                          # [ns, P, H, 4]
        efd_feat = self.efd_encoder(efd_normalize(efd_raw), n)                 # [ns, P, D]
        p_xy, p_conf, graph = self.skeleton_parser(pose.reshape(n * s, *pose.shape[2:]), flip=flip)
        nodes = joint_features(p_xy, p_conf, n, s, seqL)                       # [ns, V, 5]
        skl_feat = self.skeleton_encoder(nodes, graph, p_conf)                 # [ns, P, D]
        efd_feat, skl_feat = self.modality_dropout(efd_feat, skl_feat, n, s)
        frame_feat = self.part_aggregation(self.fusion(efd_feat, skl_feat))    # [ns, C]
        frame_feat = frame_feat.view(n, s, -1).transpose(1, 2).contiguous()    # [n, C, s]
        feat = self.set_pooling(frame_feat, seqL)                              # [n', C, 1]

        # ---------- time branch ----------
        t_embed = None
        if self.time_branch is not None:
            tokens = self.time_embedding(nodes if self.time_source != 'efd' else None,
                                         efd_raw if self.time_source != 'skeleton' else None)   # [ns, P, Dt]
            t_feat = self.time_branch(tokens, n, s, seqL)                      # [n', T_out]
            feat = torch.cat([feat, t_feat.unsqueeze(-1).to(feat.dtype)], 1)
            if self.training and self.temporal_fcs is not None:
                t_embed = self.temporal_fcs(t_feat.unsqueeze(-1))

        # ---------- head ----------
        embed_1 = self.FCs(feat)                                               # [n', E, 1]
        training_feat = {self.triplet_key: {'embeddings': embed_1, 'labels': labs}}
        if t_embed is not None:
            training_feat[TEMPORAL_AUX_KEY] = {'embeddings': t_embed, 'labels': labs}
        if self.BNNecks is not None:
            _, logits = self.BNNecks(embed_1)
            training_feat[self.ce_key] = {'logits': logits, 'labels': labs}
        visual_summary = {}
        if self.training:
            for i, a in enumerate(self.skeleton_parser.alpha().detach()):
                visual_summary['scalar/skeleton_alpha/part{}'.format(i)] = a
        return {'training_feat': training_feat, 'visual_summary': visual_summary,
                'inference_feat': {'embeddings': embed_1}}
