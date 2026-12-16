import torch
import torch.nn as nn

from ..base_model import BaseModel
from ..modules import SeparateFCs, SeparateBNNecks
from ..freqait_modules import (EFDEncoder, SkeletonParser, PartGCNEncoder, SkeletonTemporalConv, AttentionFusion,
                               ConcatFusion, joint_features,
                               PartwiseProjection, PartTransformer, TemporalTransformer, SetPooling, ClsSkipTemporal)
from ..dtfpnet import DTFPNet
from ..p_dtfpnet import PDTFPNet, part_names
from ..phase_coupling import PhaseCoupling
from utils import is_dict

SKELETON_AUX_KEY = 'skeleton_triplet'     # loss_cfg log_prefix of the skeleton auxiliary triplet loss


class FreQait(BaseModel):
    """
    FreQait: EFD (part-contour frequency) + skeleton gait recognition.

    Inputs (one sequence = two .pkl files):
        ipts[0]  EFD        [n, s, P=8, H, Co=4]
        ipts[1]  keypoints  [n, s, 17, 3]  (x, y, conf, COCO-17)

    Step 1 (spatial, per frame)
        EFD  -> harmonic selection -> embed (1D CNN, optionally dilated | per-harmonic MLP)
             -> harmonic self-attention (attn_layers, 0 = none) -> attention pooling          [n, s, 8, D]
             (efd.encoder mlp: one MLP on all harmonic values of a part instead)
        pose -> normalize -> parse 8 parts (V joint nodes) -> (pos [+ velocity]) -> GCN -> joint attention pool [n, s, 8, D]
    Step 2 (fusion + part aggregation)
        [modality dropout] -> SkeletonGait++ attention fusion | concat fusion      [n, s, 8, D]
        (fusion.type efd_only / skeleton_only: one encoder only, no fusion)
        part aggregation -> [n, s, C]            (part_aggregation.type: partwise | transformer;
                                                  transformer output both: C + cls_dim channels)
    Step 3 (temporal) -> [n, C', bins]           (temporal.type: dtfpnet | p_dtfpnet | phase_coupling | transformer | set)
    Head                                         (head.type: global (bins=1) | part (bins=8))
        SeparateFCs -> embedding [n, E, bins] -> triplet;  BNNeck -> CE if CrossEntropyLoss is in loss_cfg

    Every option is selected in model_cfg / loss_cfg, see configs/freqait/freqait_Gait3D.yaml.
    """

    def build_network(self, model_cfg):
        P = model_cfg.get('num_parts', 8)
        D = model_cfg.get('dim', 128)
        efd_cfg = model_cfg.get('efd', {})
        skl_cfg = model_cfg.get('skeleton', {})
        fus_cfg = model_cfg.get('fusion', {})
        aug_cfg = model_cfg.get('augmentation', {}) or {}
        agg_cfg, tmp_cfg = self._convert_legacy_cfg(model_cfg)
        head_cfg = model_cfg.get('head', {})

        # ---------------- Step 1 - spatial ----------------
        # fusion.type efd_only / skeleton_only: one modality; the other encoder (and the fusion) is not built,
        # so no unused parameters (DDP) and the parameter count / FLOPs are those of the single-modality model
        fus_cfg = dict(fus_cfg)
        fus_type = fus_cfg.pop('type', 'attention')
        if fus_type not in ('attention', 'concat', 'efd_only', 'skeleton_only'):
            raise ValueError("model_cfg.fusion.type must be 'attention', 'concat', 'efd_only' or 'skeleton_only', "
                             "got {}".format(fus_type))
        self.modality = {'efd_only': 'efd', 'skeleton_only': 'skeleton'}.get(fus_type, 'both')
        self.efd_encoder = None if self.modality == 'skeleton' else EFDEncoder(
            num_parts=P, dim=D, harmonic_drop_prob=aug_cfg.get('harmonic_drop_prob', 0.),
            harmonic_drop_scope=aug_cfg.get('harmonic_drop_scope', 'sequence'),
            harmonic_drop_keep_first=aug_cfg.get('harmonic_drop_keep_first', True), **efd_cfg)
        self.use_velocity = skl_cfg.get('use_velocity', False) and self.modality != 'efd'
        self.velocity_from = skl_cfg.get('velocity_from', 'batch')
        self.skeleton_flip_prob = aug_cfg.get('skeleton_flip_prob', 0.)
        if self.modality == 'efd':
            self.skeleton_parser = self.skeleton_encoder = self.skeleton_temporal = self.skeleton_aux = None
        else:
            self._build_skeleton(P, D, skl_cfg, aug_cfg)

        # ---------------- Step 2 - fusion ----------------
        self.modality_drop_prob = aug_cfg.get('modality_drop_prob', 0.)
        if self.modality != 'both':
            self.modality_drop_prob = 0.              # nothing to drop with one modality
            self.fusion = None
        elif fus_type == 'attention':
            self.fusion = AttentionFusion(D, **fus_cfg)
        else:
            self.fusion = ConcatFusion(D, **fus_cfg)
        if hasattr(self, 'msg_mgr') and self.modality != 'both':
            self.msg_mgr.log_info('Single modality: {} only (fusion and modality dropout off)'.format(self.modality))
        self._build_rest(model_cfg, P, D, agg_cfg, tmp_cfg, head_cfg)

    def _build_skeleton(self, P, D, skl_cfg, aug_cfg):
        self.skeleton_parser = SkeletonParser(
            parts=skl_cfg.get('parts'), conf_thresh=skl_cfg.get('conf_thresh', 0.1),
            mode=skl_cfg.get('mode', 'data'), edge_sigma=skl_cfg.get('edge_sigma', 8.0),
            canvas_height=skl_cfg.get('canvas_height', 128.0), edge_conf=skl_cfg.get('edge_conf', False),
            edge_alpha=skl_cfg.get('edge_alpha', 1.0), learn_alpha=skl_cfg.get('learn_alpha', False),
            virtual_require_both=skl_cfg.get('virtual_require_both', True),
            frame_drop_prob=aug_cfg.get('frame_drop_prob', 0.), joint_drop_prob=aug_cfg.get('joint_drop_prob', 0.),
            joint_noise_std=aug_cfg.get('joint_noise_std', 0.))
        if self.skeleton_parser.P != P:
            raise ValueError('model_cfg.skeleton.parts has {} parts but num_parts is {}; give one joint group '
                             'per EFD part, in the same order'.format(self.skeleton_parser.P, P))
        # velocity_from: batch    -> difference to the previous frame of the batch (needs ordered sampling)
        #                sequence -> difference to the previous frame of the original sequence: the data loader
        #                            adds that frame to every sampled keypoint frame ([17, 3] -> [17, 6]),
        #                            so the velocity stays correct with unordered sampling
        if self.velocity_from not in ('batch', 'sequence'):
            raise ValueError("model_cfg.skeleton.velocity_from must be 'batch' or 'sequence'")
        if self.use_velocity and self.velocity_from == 'sequence':
            for key in ('trainer_cfg', 'evaluator_cfg'):
                sampler_cfg = (self.cfgs.get(key) or {}).get('sampler')
                if sampler_cfg is not None:
                    sampler_cfg['prev_frame_inputs'] = [1]      # input 1 = keypoints (input 0 = EFD)
            if hasattr(self, 'msg_mgr'):    # (not set when the network is built alone, e.g. model_complexity.py)
                self.msg_mgr.log_info('Skeleton velocity from the original sequence (previous frame added by the loader)')
        self.skeleton_encoder = PartGCNEncoder(
            part_of_node=self.skeleton_parser.part_of_node.tolist(), in_channels=5 if self.use_velocity else 3,
            hidden_dim=skl_cfg.get('hidden_dim', 64), dim=D, dropout=skl_cfg.get('dropout', 0.1))
        # temporal_dilations: dilated temporal conv on the skeleton part features (short-term motion) before
        # the fusion; null = off (each frame on its own, as before)
        dil = skl_cfg.get('temporal_dilations')
        self.skeleton_temporal = SkeletonTemporalConv(D, dil, skl_cfg.get('dropout', 0.1)) if dil else None
        # aux_loss: an extra triplet loss on the skeleton features alone (max over frames per part ->
        # SeparateFCs), training only, so the skeleton branch is trained even when the EFD dominates the fusion;
        # loss_cfg needs a TripletLoss with log_prefix skeleton_triplet (its loss_term_weight = aux weight)
        self.skeleton_aux = None
        if skl_cfg.get('aux_loss', False):
            prefixes = [c.get('log_prefix') for c in self._loss_cfgs()]
            if SKELETON_AUX_KEY not in prefixes:
                raise ValueError("skeleton.aux_loss needs a TripletLoss in loss_cfg with log_prefix '{}'"
                                 .format(SKELETON_AUX_KEY))
            self.skeleton_aux_pool = SetPooling(num_nodes=P * D, num_parts=P)               # [n, D, P]
            self.skeleton_aux = SeparateFCs(P, D, skl_cfg.get('aux_embed_dim', 256))

    def _loss_cfgs(self):
        loss_cfgs = self.cfgs.get('loss_cfg', [])
        return [loss_cfgs] if is_dict(loss_cfgs) else list(loss_cfgs)

    def _build_rest(self, model_cfg, P, D, agg_cfg, tmp_cfg, head_cfg):
        # ---------------- part aggregation ----------------
        agg_type = agg_cfg.get('type', 'partwise')
        frame_dim = agg_cfg.get('out_dim', D)
        if agg_type == 'partwise':
            self.part_aggregation = PartwiseProjection(num_parts=P, dim=D, out_dim=frame_dim)
        elif agg_type == 'transformer':
            self.part_aggregation = PartTransformer(num_parts=P, dim=D, out_dim=frame_dim,
                                                    **agg_cfg.get('transformer', {}))
        else:
            raise ValueError("part_aggregation.type must be 'partwise' or 'transformer'")
        frame_dim = getattr(self.part_aggregation, 'out_dim', frame_dim)   # transformer output 'both': C + cls_dim
        # stage frame   : part aggregation per frame, then the temporal module (default)
        # stage sequence: max over frames per part first ([n, P, D], GaitSet / GaitBase order), then the part
        #                 aggregation once per sequence; needs temporal.type set (pooling is already done)
        self.agg_stage = agg_cfg.get('stage', 'frame')
        if self.agg_stage not in ('frame', 'sequence'):
            raise ValueError("part_aggregation.stage must be 'frame' or 'sequence'")
        if self.agg_stage == 'sequence':
            if tmp_cfg.get('type', 'dtfpnet') != 'set':
                raise ValueError("part_aggregation.stage 'sequence' needs temporal.type 'set' "
                                 "(the frames are max-pooled before the part aggregation)")
            self.part_pool = SetPooling(num_nodes=P * D)

        # frame feature made of P part channel groups (partwise, or transformer with output: tokens;
        # output both is part tokens + a CLS block, so it is not part-structured as a whole)
        part_structured = agg_type == 'partwise' or getattr(self.part_aggregation, 'output', 'cls') == 'tokens'
        need_parts = "needs part channel groups: part_aggregation.type 'partwise' or transformer with output 'tokens'"

        # ---------------- Head type ----------------
        head_type = head_cfg.get('type', 'global')
        if head_type not in ('global', 'part'):
            raise ValueError("head.type must be 'global' or 'part'")
        if head_type == 'part' and not part_structured:
            raise ValueError("head.type 'part' " + need_parts + " (the CLS output mixes all parts into every channel).")
        part_bins = P if head_type == 'part' else None

        # ---------------- Step 3 - temporal ----------------
        tmp_type = tmp_cfg.get('type', 'dtfpnet')
        if tmp_type == 'dtfpnet':
            dtf_cfg = dict(tmp_cfg.get('dtfpnet', {}))
            if 'clip_len' not in dtf_cfg:   # default: the training clip length (test-time windows)
                dtf_cfg['clip_len'] = self.cfgs['trainer_cfg']['sampler'].get('frames_num_fixed', 30)
            self.temporal = DTFPNet(num_nodes=frame_dim, num_parts=part_bins, **dtf_cfg)
        elif tmp_type == 'p_dtfpnet':
            # transformer output 'both': part tokens -> P-DTFPNet, CLS -> set pooling, concatenated (ClsSkipTemporal)
            cls_skip = agg_type == 'transformer' and self.part_aggregation.output == 'both'
            if not (part_structured or cls_skip):
                raise ValueError("temporal.type 'p_dtfpnet' " + need_parts + " or 'both' (its graph nodes are the parts).")
            if cls_skip and head_type != 'global':
                raise ValueError("temporal.type 'p_dtfpnet' with transformer output 'both' needs head.type 'global' "
                                 "(the CLS summary has no part axis).")
            p_cfg = dict(tmp_cfg.get('p_dtfpnet', {}))
            if 'clip_len' not in p_cfg:    # default: the training clip length (test-time windows)
                p_cfg['clip_len'] = self.cfgs['trainer_cfg']['sampler'].get('frames_num_fixed', 30)
            part_dim = agg_cfg.get('out_dim', D) if cls_skip else frame_dim
            self.temporal = PDTFPNet(num_nodes=part_dim, num_parts=P, head_part=head_type == 'part', **p_cfg)
            if cls_skip:
                self.temporal = ClsSkipTemporal(self.temporal, part_dim, frame_dim - part_dim)
        elif tmp_type == 'phase_coupling':
            if not part_structured:
                raise ValueError("temporal.type 'phase_coupling' " + need_parts + " (it pairs the parts).")
            if head_type != 'global':
                raise ValueError("temporal.type 'phase_coupling' needs head.type 'global' "
                                 "(its embedding is built from part pairs, there is no part axis).")
            pc_cfg = dict(tmp_cfg.get('phase_coupling', {}))
            if 'clip_len' not in pc_cfg:   # default: the training clip length (fixed FFT length)
                pc_cfg['clip_len'] = self.cfgs['trainer_cfg']['sampler'].get('frames_num_fixed', 30)
            self.temporal = PhaseCoupling(num_nodes=frame_dim, num_parts=P, **pc_cfg)
        elif tmp_type == 'transformer':
            ttf_cfg = dict(tmp_cfg.get('transformer', {}))
            if 'clip_len' not in ttf_cfg:   # default: the training clip length
                ttf_cfg['clip_len'] = self.cfgs['trainer_cfg']['sampler'].get('frames_num_fixed', 30)
            self.temporal = TemporalTransformer(num_nodes=frame_dim, num_parts=part_bins, **ttf_cfg)
        elif tmp_type == 'set':
            self.temporal = SetPooling(num_nodes=frame_dim, num_parts=part_bins)
        else:
            raise ValueError("temporal.type must be 'dtfpnet', 'p_dtfpnet', 'phase_coupling', 'transformer' or 'set'")

        # ---------------- Head ----------------
        bins = part_bins or 1
        embed_dim = head_cfg.get('embed_dim', 256)
        self.FCs = SeparateFCs(bins, self.temporal.out_dim, embed_dim)

        # losses: the training_feat keys must match the log_prefix of loss_cfg
        prefix = {}
        for c in self._loss_cfgs():                       # first loss of each type; the skeleton aux loss is separate
            if c['log_prefix'] != SKELETON_AUX_KEY:
                prefix.setdefault(c['type'], c['log_prefix'])
        self.triplet_key = prefix.get('TripletLoss', 'triplet')
        self.ce_key = prefix.get('CrossEntropyLoss')
        self.use_bnneck = self.ce_key is not None
        if self.use_bnneck:
            if 'SeparateBNNecks' not in model_cfg:
                raise ValueError('CrossEntropyLoss needs model_cfg.SeparateBNNecks.class_num (number of training IDs)')
            self.BNNecks = SeparateBNNecks(bins, embed_dim, class_num=model_cfg['SeparateBNNecks']['class_num'])
        self.inference_use_emb2 = model_cfg.get('use_emb2', False) and self.use_bnneck

    def _convert_legacy_cfg(self, model_cfg):
        """
        Old configs had top-level `transformer` (part transformer) and `dtfpnet` keys.
        They are mapped to part_aggregation.type=transformer / temporal.type=dtfpnet,
        which is exactly the old architecture.
        """
        agg_cfg = dict(model_cfg.get('part_aggregation', {}))
        tmp_cfg = dict(model_cfg.get('temporal', {}))
        if 'transformer' in model_cfg and 'part_aggregation' not in model_cfg:
            old = dict(model_cfg['transformer'])
            agg_cfg = {'type': 'transformer', 'out_dim': old.pop('out_dim', model_cfg.get('dim', 128)),
                       'transformer': old}
            self.msg_mgr.log_warning('Legacy config: model_cfg.transformer -> part_aggregation (type: transformer)')
        if 'dtfpnet' in model_cfg and 'temporal' not in model_cfg:
            tmp_cfg = {'type': 'dtfpnet', 'dtfpnet': dict(model_cfg['dtfpnet'])}
            self.msg_mgr.log_warning('Legacy config: model_cfg.dtfpnet -> temporal (type: dtfpnet)')
        unknown = {'transformer', 'dtfpnet'} & set(model_cfg)
        if unknown and 'part_aggregation' in model_cfg and 'temporal' in model_cfg:
            self.msg_mgr.log_warning('Ignored legacy keys {} (part_aggregation / temporal are set).'.format(unknown))
        return agg_cfg, tmp_cfg

    def load_state_dict(self, state_dict, strict=True):
        """Accept checkpoints of the old layouts (`transformer.*` part transformer, GIN `mlp` weights,
        fixed-size parts: joint embedding [P, K, D] and stored skeleton graph buffers)."""
        new_sd = type(state_dict)()
        for k, v in state_dict.items():
            if k.startswith('transformer.'):
                k = 'part_aggregation.' + k[len('transformer.'):]
            if k.startswith('temporal.gconvs_') and '.mlp.' in k:
                continue  # unused GIN mlp of the original DTFPNet layer
            if k.startswith('skeleton_parser.') and k.split('.')[-1] in ('part_index', 'topology', 'edge_graph'):
                continue  # graph buffers are rebuilt from the config
            if k == 'skeleton_encoder.joint_embedding' and v.dim() == 3:
                v = v.reshape(-1, v.shape[-1])  # [P, K, D] -> [V, D]
            new_sd[k] = v
        return super().load_state_dict(new_sd, strict=strict)

    def init_parameters(self):
        # keep PyTorch default initialisation (DTFPNet relies on it, see its README)
        pass

    @torch.no_grad()
    def learned_weights_report(self):
        """text of the learned graph weights (skeleton alpha, P-DTFPNet graphs), written at the final test"""
        lines = ['Learned weights (iteration {})'.format(self.iteration), '']
        parser = self.skeleton_parser
        if getattr(parser, 'mode', None) == 'image':
            alpha = parser.alpha().float().cpu().tolist()
            lines.append('Skeleton alpha ({}):'.format('learned' if parser.learn_alpha else 'fixed'))
            lines += ['  {}: {:.4f}'.format(n, a) for n, a in zip(part_names(len(alpha)), alpha)]
            lines.append('')
        if hasattr(self.temporal, 'report'):
            lines += self.temporal.report()
        return '\n'.join(lines) + '\n'

    @staticmethod
    def _shuffle_frames(x, seqL, block=0):
        """test-time check (model_cfg.test_shuffle_frames): random frame order inside every sequence,
        block > 0: only inside blocks of `block` frames.  x [n, C, s]"""
        def perm(L, start):
            if not block:
                return start + torch.randperm(L, device=x.device)
            return torch.cat([start + b + torch.randperm(min(block, L - b), device=x.device)
                              for b in range(0, L, block)])
        lengths = [x.size(-1)] if seqL is None else seqL[0].data.cpu().numpy().tolist()
        idx, start = [], 0
        for L in lengths:
            idx.append(perm(L, start))
            start += L
        return x[:, :, torch.cat(idx)]

    def modality_dropout(self, efd_feat, skl_feat, n, s):
        """training only: per sequence, drop the EFD or the skeleton features (each with prob p/2)."""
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
        efd, pose = ipts[0], ipts[1]
        n, s = efd.shape[:2]
        assert pose.shape[:2] == (n, s), 'EFD and keypoint sequences must have the same length'
        pose_prev = None
        if pose.size(-1) == 6:                  # [.., 17, 6]: + previous frame of the original sequence
            pose, pose_prev = pose[..., :3], pose[..., 3:]
        elif self.training and self.use_velocity and self.velocity_from == 'sequence':
            raise ValueError('skeleton.velocity_from sequence: the loader did not add the previous frame')

        # ---------- Step 1: spatial (frame level) ----------
        efd_feat = skl_feat = None
        if self.efd_encoder is not None:
            efd_feat = self.efd_encoder(efd.reshape(n * s, *efd.shape[2:]), n)    # [ns, P, D]
        skl_aux = None
        if self.skeleton_encoder is not None:
            flip = None
            if self.training and self.skeleton_flip_prob > 0:   # left-right mirror, the same for every frame of a sequence
                flip = (torch.rand(n, device=pose.device) < self.skeleton_flip_prob).repeat_interleave(s)
            p_xy, p_conf, graph = self.skeleton_parser(pose.reshape(n * s, *pose.shape[2:]), flip=flip)
            prev = None
            if self.use_velocity and pose_prev is not None:   # same normalization (and augmentation) as the frame
                prev = self.skeleton_parser(pose_prev.reshape(n * s, *pose_prev.shape[2:]), with_graph=False,
                                            flip=flip)[:2]
            feats = joint_features(p_xy, p_conf, n, s, seqL, self.use_velocity, prev)  # [ns, V, 3 or 5]
            skl_feat = self.skeleton_encoder(feats, graph, p_conf)                # [ns, P, D]
            if self.skeleton_temporal is not None:
                skl_feat = self.skeleton_temporal(skl_feat, n, s, seqL)           # [ns, P, D]
            if self.training and self.skeleton_aux is not None:                   # before the modality dropout
                P_, D_ = skl_feat.shape[1:]
                aux = skl_feat.view(n, s, P_ * D_).transpose(1, 2).contiguous()   # [n, P*D, s]
                skl_aux = self.skeleton_aux(self.skeleton_aux_pool(aux, seqL))    # [n, E, P]

        # ---------- Step 2: fusion + part aggregation ----------
        if self.modality == 'both':
            efd_feat, skl_feat = self.modality_dropout(efd_feat, skl_feat, n, s)
            fused = self.fusion(efd_feat, skl_feat)                               # [ns, P, D]
        else:                                                                     # single modality: no fusion
            fused = efd_feat if self.modality == 'efd' else skl_feat
        if self.agg_stage == 'sequence':
            # max over frames per part and channel, then the part aggregation once per sequence
            P, D = fused.shape[1:]
            part_seq = fused.view(n, s, P * D).transpose(1, 2).contiguous()       # [n, P*D, s]
            part_seq = self.part_pool(part_seq, seqL)                             # [n', P*D, 1]
            seq_agg = self.part_aggregation(part_seq.view(-1, P, D))              # [n', C]
            seq_feat = self.temporal(seq_agg.unsqueeze(-1))                       # [n', C', bins] (set: reshape only)
        else:
            frame_feat = self.part_aggregation(fused)                             # [ns, C]
            frame_feat = frame_feat.view(n, s, -1).transpose(1, 2).contiguous()   # [n, C, s]
            if not self.training and self.cfgs['model_cfg'].get('test_shuffle_frames', False):
                frame_feat = self._shuffle_frames(frame_feat, seqL, self.cfgs['model_cfg'].get('test_shuffle_block', 0))

            # ---------- Step 3: temporal ----------
            seq_feat = self.temporal(frame_feat, seqL)                            # [n', C', bins]

        # ---------- head ----------
        embed_1 = self.FCs(seq_feat)                                              # [n', E, bins]
        training_feat = {self.triplet_key: {'embeddings': embed_1, 'labels': labs}}
        if skl_aux is not None:
            training_feat[SKELETON_AUX_KEY] = {'embeddings': skl_aux, 'labels': labs}
        embed = embed_1
        if self.use_bnneck:
            embed_2, logits = self.BNNecks(embed_1)
            training_feat[self.ce_key] = {'logits': logits, 'labels': labs}
            if self.inference_use_emb2:
                embed = embed_2

        visual_summary = {}
        if self.training and self.skeleton_parser is not None and self.skeleton_parser.learn_alpha:      # tensorboard: scalar/skeleton_alpha/part<i>
            for i, a in enumerate(self.skeleton_parser.alpha().detach()):
                visual_summary['scalar/skeleton_alpha/part{}'.format(i)] = a
        return {
            'training_feat': training_feat,
            'visual_summary': visual_summary,
            'inference_feat': {'embeddings': embed},
        }
