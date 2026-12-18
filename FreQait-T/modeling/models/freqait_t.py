import torch
import torch.nn.functional as F

from ..base_model import BaseModel
from ..modules import SeparateFCs, SeparateBNNecks
from ..freqait_t_modules import (efd_normalize, efd_flip, EFDEncoder, SkeletonParser, joint_features, PartGCNEncoder,
                                 AttentionFusion, PartTransformer, SetPooling, TimeEmbedding, TimeBranch,
                                 TemporalConvNet)
from ..p_dtfpnet import part_names
from utils import is_dict

TEMPORAL_AUX_KEY = 'temporal_triplet'       # loss_cfg log_prefix of the time-branch triplet loss
TEMPORAL_CE_KEY = 'temporal_softmax'        # loss_cfg log_prefix of the time-branch CE loss (fusion: late)


class FreQaitT(BaseModel):
    """
    FreQait-T: the FreQait 67% model (spatial path, fixed) + an optional time branch.

    inputs: unnormalized EFD [n, s, P, H, 4] (EFD-Analysis normalize: false), keypoints [n, s, 17, 3]
    augmentation.flip_prob: left-right mirror of a whole sequence, both modalities (training)

    spatial path (per frame, then max over frames):
        efd_normalize -> EFDEncoder [-> TCN (tcn.efd)] ┐
        SkeletonParser -> GCN blocks [each -> TCN (tcn.skeleton)] ┴ AttentionFusion -> PartTransformer (CLS)
        -> [n, s, C] -> max -> [n, C]
    TCN (model_cfg.tcn): residual dilated temporal convolutions on the per-frame part / joint tokens, identity at
    initialisation; frame order used inside the spatial path, max pooling kept
    time branch (temporal.enable):
        raw signals (temporal.input: skeleton | efd | both) -> TimeEmbedding [n, s, P, Dt]
        -> temporal.model (transformer | glgait | p_dtfpnet) on clip_len clips -> [n, out_dim]
    head (temporal.fusion):
      early: [C + out_dim] -> SeparateFCs -> embedding (triplet) -> BNNeck -> CE
             time branch only: SeparateFCs -> embedding (temporal_triplet loss, training only; aux_loss)
      late : spatial [C] -> SeparateFCs -> embedding e_s (triplet) -> BNNeck -> CE   (= the temporal-off head)
             time    [out_dim] -> SeparateFCs -> embedding e_t (temporal_triplet) -> BNNeck -> CE (temporal_softmax)
             the two paths share no trainable parameter and no loss; test embedding
             [e_s / |e_s|, late_weight * e_t / |e_t|]  (euclidean distance^2 = d_s^2 + late_weight^2 d_t^2)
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
        self.late = self.use_temporal and tmp_cfg.get('fusion', 'early') == 'late'
        if self.use_temporal and tmp_cfg.get('fusion', 'early') not in ('early', 'late'):
            raise ValueError("model_cfg.temporal.fusion must be 'early' or 'late'")
        self.late_weight = float(tmp_cfg.get('late_weight', 1.0))

        # ---------------- head ----------------
        embed_dim = head_cfg.get('embed_dim', 256)
        self.FCs = SeparateFCs(1, C if self.late else C + T_out, embed_dim)
        loss_cfgs = self._loss_cfgs()
        prefix = {}
        for c in loss_cfgs:
            if c['log_prefix'] not in (TEMPORAL_AUX_KEY, TEMPORAL_CE_KEY):
                prefix.setdefault(c['type'], c['log_prefix'])
        self.triplet_key = prefix.get('TripletLoss', 'triplet')
        self.ce_key = prefix.get('CrossEntropyLoss')
        self.BNNecks = SeparateBNNecks(1, embed_dim, class_num=model_cfg['SeparateBNNecks']['class_num']) \
            if self.ce_key else None

        # ---------------- TCN in the spatial path (built after the head: its initialisation does not change) ----------------
        tcn_cfg = dict(model_cfg.get('tcn', {}) or {})
        self.tcn_efd_on, self.tcn_skl_on = bool(tcn_cfg.pop('efd', False)), bool(tcn_cfg.pop('skeleton', False))
        self.efd_tcn = TemporalConvNet(D, **tcn_cfg) if self.tcn_efd_on else None
        if self.tcn_skl_on:
            self.skeleton_encoder.add_tcn(**tcn_cfg)
        if hasattr(self, 'msg_mgr'):
            rf = 1 + (tcn_cfg.get('kernel', 3) - 1) * sum(tcn_cfg.get('dilations', (1, 2, 4))) \
                if (self.tcn_efd_on or self.tcn_skl_on) else 0
            self.msg_mgr.log_info('TCN: efd {}, skeleton {}{}'.format(
                self.tcn_efd_on, self.tcn_skl_on, ' ({}; receptive field {} frames)'.format(tcn_cfg, rf) if rf else ''))

        # ---------------- time branch (built last: the spatial path initialisation does not change) ----------------
        self.time_embedding = self.time_branch = self.temporal_fcs = self.temporal_BNNecks = None
        if self.use_temporal:
            Dt = tmp_cfg.get('token_dim', 64)
            self.time_source = tmp_cfg.get('input', 'both')
            self.time_embedding = TimeEmbedding(self.time_source, P, self.skeleton_parser.part_sizes, Dt,
                                                efd_harmonics=tmp_cfg.get('efd_harmonics', 4),
                                                num_coeffs=efd_cfg.get('num_coeffs', 4),
                                                token_fusion=tmp_cfg.get('token_fusion', 'sum'))
            model = tmp_cfg.get('model', 'transformer')
            self.time_branch = TimeBranch(model, P, Dt, self.clip_len, tmp_cfg.get('clip_stride'), T_out,
                                          tmp_cfg.get(model, {}))
            prefixes = [c['log_prefix'] for c in loss_cfgs]
            if self.late or tmp_cfg.get('aux_loss', True):        # late: the time embedding is always trained
                if TEMPORAL_AUX_KEY not in prefixes:
                    raise ValueError("temporal ({}) needs a TripletLoss with log_prefix '{}' in loss_cfg".format(
                        'fusion late' if self.late else 'aux_loss', TEMPORAL_AUX_KEY))
                self.temporal_fcs = SeparateFCs(1, T_out, embed_dim)
            if self.late and TEMPORAL_CE_KEY in prefixes:         # early: temporal_softmax is not used
                self.temporal_BNNecks = SeparateBNNecks(1, embed_dim,
                                                        class_num=model_cfg['SeparateBNNecks']['class_num'])
        if hasattr(self, 'msg_mgr'):
            self.msg_mgr.log_info('Clip length {} frames; time branch {}'.format(
                self.clip_len, '{} / input {} / efd_harmonics {} / token_fusion {} / fusion {}{}'.format(
                    tmp_cfg.get('model', 'transformer'), self.time_source, tmp_cfg.get('efd_harmonics', 4),
                    tmp_cfg.get('token_fusion', 'sum') if self.time_source == 'both' else '-',
                    'late' if self.late else 'early',
                    ' (late_weight {}, temporal CE {})'.format(self.late_weight, self.temporal_BNNecks is not None)
                    if self.late else '')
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
        if self.efd_tcn is not None:
            efd_feat = self.efd_tcn(efd_feat, n, s, seqL)
        p_xy, p_conf, graph = self.skeleton_parser(pose.reshape(n * s, *pose.shape[2:]), flip=flip)
        nodes = joint_features(p_xy, p_conf, n, s, seqL)                       # [ns, V, 5]
        skl_feat = self.skeleton_encoder(nodes, graph, p_conf, n, s, seqL)     # [ns, P, D]
        efd_feat, skl_feat = self.modality_dropout(efd_feat, skl_feat, n, s)
        frame_feat = self.part_aggregation(self.fusion(efd_feat, skl_feat))    # [ns, C]
        frame_feat = frame_feat.view(n, s, -1).transpose(1, 2).contiguous()    # [n, C, s]
        feat = self.set_pooling(frame_feat, seqL)                              # [n', C, 1]

        # ---------- time branch ----------
        t_embed = None
        if self.time_branch is not None:
            tokens = self.time_embedding(nodes if self.time_source != 'efd' else None,
                                         efd_raw if self.time_source != 'skeleton' else None)   # [ns, P, Dt]
            t_feat = self.time_branch(tokens, n, s, seqL).unsqueeze(-1)        # [n', T_out, 1]
            if not self.late:
                feat = torch.cat([feat, t_feat.to(feat.dtype)], 1)
            if self.temporal_fcs is not None and (self.late or self.training):
                t_embed = self.temporal_fcs(t_feat)                            # [n', E, 1]

        # ---------- head ----------
        embed_1 = self.FCs(feat)                                               # [n', E, 1]
        training_feat = {self.triplet_key: {'embeddings': embed_1, 'labels': labs}}
        if t_embed is not None and self.training:
            training_feat[TEMPORAL_AUX_KEY] = {'embeddings': t_embed, 'labels': labs}
            if self.temporal_BNNecks is not None:
                _, t_logits = self.temporal_BNNecks(t_embed)
                training_feat[TEMPORAL_CE_KEY] = {'logits': t_logits, 'labels': labs}
        if self.BNNecks is not None:
            _, logits = self.BNNecks(embed_1)
            training_feat[self.ce_key] = {'logits': logits, 'labels': labs}
        inference = embed_1
        if self.late:                                                          # test: both embeddings, unit norm
            inference = torch.cat([F.normalize(embed_1.float(), dim=1),
                                   self.late_weight * F.normalize(t_embed.float(), dim=1)], 1)
        visual_summary = {}
        if self.training:
            for i, a in enumerate(self.skeleton_parser.alpha().detach()):
                visual_summary['scalar/skeleton_alpha/part{}'.format(i)] = a
        return {'training_feat': training_feat, 'visual_summary': visual_summary,
                'inference_feat': {'embeddings': inference}}
