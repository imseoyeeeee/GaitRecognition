# FreQait

EFD (part-contour frequency features) + skeleton gait recognition, built on the OpenGait training framework.

```
EFD [T,8,H,4] ─ (ellipse) ─ harmonic embed ─ [harmonic attention] ─ pool ──┐
                                                                            ├─ Fusion ─ Part Aggregation ─ Temporal ─ Head
Keypoints [T,17,3] ─ +neck/mid-hip ─ part graph (+ α·Gaussian) ─ GCN ─ joint attn pool ┘   [B,T,8,D]   [B,T,C]   [B,C',bins]

Current default config: EFD8-unnorm data, efd.input ellipse, efd.encoder attention with efd.embed cnn
(dilated, cnn_dilations [1, 2, 4, 8, 16]) and attn_layers 0, skeleton mode image (learn_alpha, edge_conf, use_velocity),
attention fusion, part_aggregation transformer (output both), temporal set, head global, triplet + CE.
```

| File | Content |
|---|---|
| `modeling/models/freqait.py` | `FreQait` model (BaseModel) |
| `modeling/freqait_modules.py` | EFD encoder, skeleton parser/GCN, fusion, part aggregation, temporal transformer / set pooling |
| `modeling/fre_modules.py` | attention blocks used by `freqait_modules.py` (transformer block, attention pooling) |
| `modeling/dtfpnet.py` | DTFPNet temporal head (port of `DTFPNet-DAAC/DTFPNet_temp`) |
| `modeling/p_dtfpnet.py` | P-DTFPNet: DTFPNet with the 8 parts as graph nodes (gait prior + coupling graph) |
| `modeling/phase_coupling.py` | part-pair cross-spectra (relative phase) temporal head |
| `evaluation/evaluator.py` | `evaluate_probe_gallery` (Rank-k / mAP / mINP) |
| `configs/freqait/freqait_Gait3D.yaml` | config (every ablation switch is listed in it) |
| `utils/run_dir.py` | run folders `output/<temporal>/<spatial>/train<k>/` + `settings.md` |
| `sweep.py` | grid of training runs, results table (see 4.) |
| `datasets/merge_efd_pose.py` | merges EFD + pose pkls into the OpenGait layout |

## 1. Data

Option A: give one folder per modality (order = `[EFD, keypoints]`). Sequences are matched by `<ID>/<CAM>/<SEQ>`:
```yaml
data_cfg:
  dataset_root:
    - <...>/Gait3D/efd    # <ID>/<CAM>/<SEQ>/<SEQ>.pkl  or  <ID>/<CAM>/<SEQ>.pkl
    - <...>/Gait3D/pose
  max_len_diff: 5         # frame numbers are trimmed to the shorter one; a warning is logged above this
```
A sequence must exist in every root (otherwise it is skipped and the count is logged).

Option B: merge both into a single `dataset_root`:
```
python datasets/merge_efd_pose.py \
  --efd_root  <EFD-Analysis output>/EFD8 \
  --pose_root <pose pkl root> \
  --out_root  <dataset_root>
```
Result: `<dataset_root>/<ID>/<CAM>/<SEQ>/00-efd.pkl` (`[T, 8, H, 4]`) and `01-pose.pkl` (`[T, 17, 3]`, COCO-17 x/y/conf).
The partition json needs `TRAIN_SET` / `TEST_SET` (and `PROBE_SET` when using `probe_json`).

## 2. Train / test  (run from this folder)

```
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 \
  main.py --cfgs configs/freqait/freqait_Gait3D.yaml --phase train --log_to_file

CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 \
  main.py --cfgs output/set/cnnattention/train1/config.yaml --phase test \
  --ckpt output/set/cnnattention/train1/checkpoints/FreQait-40000.pt
```
`evaluator_cfg.sampler.batch_size` must equal the number of GPUs.

Every training run gets a new folder:
```
output/<temporal>/<spatial>/train<k>/      temporal: dtfp | pdtfp | phase | transformer | set
    checkpoints/<save_name>-<iter>.pt      spatial : cnnattention | mlpattention | mlp  (efd.embed + efd.encoder)
    summary/   logs/                       k       : 1, 2, 3, ... (next free number)
    settings.md                            settings the folder names do not show (dims, EFD input, cnn_dilations,
                                           skeleton, part transformer output, fusion, ...) + full config
    config.yaml                            the training config
```
* Test: `--ckpt <checkpoint>` is required; the test log goes to that run folder. Use the run's `config.yaml` as `--cfgs`, so the model matches the checkpoint (you may still edit evaluator settings in it).
* Resume a stopped training run: `--phase train --ckpt <run>/checkpoints/<save_name>-<iter>.pt` (continues in the same folder).

## 3. Probe-gallery protocol

`evaluator_cfg.probe_gallery` either takes an explicit probe list (`probe_json`, Gait3D style: `"ID-CAM-SEQ"` entries)
or selects probe / gallery sequences by type/view (`probe: {types: [...]}`, `gallery: {types: [...]}`).
Options: `exclude_same_view`, `per_view`, `ranks`.

## 4. Sweep (several training runs)

```
python sweep.py                  # every combination of GRID, one run at a time
python sweep.py --parallel 2     # two runs at once on the same GPU
python sweep.py --dry_run        # only write the configs and print the plan
python sweep.py --sweep_dir output/sweeps/<name>   # continue: finished runs are skipped
```
Edit `GRID` (yaml key path -> values), `SKIP` and `LINKED` at the top of `sweep.py`.
Results: `output/sweeps/<date-time>/results.md` / `results.csv` (final and best Top-1 / Top-5 / mAP per run).

## Notes

* EFD input: EFD-Analysis now writes non-normalized coefficients by default (`EFD{n}-unnorm/`, limb swing angle kept, start point aligned, divided by body height). Point `dataset_root` at that folder.
* Loss: triplet + BNNeck/CE by default. Removing the `CrossEntropyLoss` entry from `loss_cfg` gives triplet only; the BNNeck is built only when that entry exists (`SeparateBNNecks.class_num` = number of training IDs).
* EFD encoder ablation (`model_cfg.efd`):
  * `input`: `raw` (a, b, c, d per harmonic) or `ellipse`: every harmonic is converted to its ellipse parameters (closed-form 2x2 SVD) `(A, B, e·cos2φ, e·sin2φ, A·cos2θ, A·sin2θ)` with semi-axes A, B (B signed), orientation φ, phase θ and elongation e = A − |B|. A rotation of the part only changes φ, so the limb swing angle and the part shape are separated. The angles are weighted by e / A so near-circular or vanishing harmonics give ~0.
  * `encoder`: `attention` (embed → harmonic self-attention → attention pooling) or `mlp` (one MLP on all harmonic values of a part, baseline).
  * `embed` (encoder `attention` only): `cnn` (1D CNN along the harmonic axis, mixes neighbouring harmonics) or `mlp` (the same small MLP on every harmonic token; harmonic relations are left to the attention).
  * `cnn_dilations` (embed `cnn`): `null` = 3 convs with kernel 3 (each harmonic sees 7 neighbours); a list such as `[1, 2, 4, 8, 16]` = dilated convs with receptive field 1 + 2·Σd = 63, so every harmonic sees all 32.
  * `attn_layers`: depth of the harmonic self-attention; `0` = none (embed → attention pooling only).
* `efd.harmonics`: an int `n` uses harmonics `0..n-1`; a list uses only those indices (0 = 1st harmonic). Indices refer to the stored harmonic axis (32 with the current EFD-Analysis fineefd.yaml).
* `skeleton.use_velocity`: adds joint velocity (frame difference × confidence, zero at sequence starts) to the GCN input.
* `augmentation` (training only, 0 disables): `frame_drop_prob`, `joint_drop_prob`, `joint_noise_std` on the skeleton, `modality_drop_prob`, which zeroes the EFD or skeleton features of a sequence, and `harmonic_drop_prob` on the EFD: each selected harmonic is switched off (its BatchNorm-normalized coefficients set to 0) with this probability, the same harmonics in every frame of a sequence (`harmonic_drop_scope: sequence`, per part) or per frame (`frame`); the first selected harmonic (the 1st harmonic when `efd.harmonics` includes 0) is kept unless `harmonic_drop_keep_first: false`.
* `head.type`: `global` (one embedding) or `part` (one embedding per part, 8 bins). `part` needs part channel groups (`part_aggregation.type: partwise`, or `transformer` with `output: tokens`) and `temporal.type: dtfpnet | p_dtfpnet | set`.
* Inputs are always the EFD tensor and keypoint coordinates (`NoOperation` transforms); no silhouette / heatmap image goes into the network.
* Virtual joints 17 (neck = mid-shoulder) and 18 (mid-hip) are computed inside the model from the 17 COCO keypoints, so the pose data stays `[T, 17, 3]`. Their position and confidence are the mean (= median of two) of the two source joints (shoulders / hips). With `skeleton.virtual_require_both: true` (default) the confidence is 0 when either source joint is below `conf_thresh`, because the midpoint is unreliable then.
* `skeleton.parts`: one joint group per EFD part, in the EFD part order. A list `[a, b, c]` is a chain; `{joints: all, topology: skeleton}` uses all 19 joints (COCO-17 + neck + mid-hip) connected by the human skeleton bones, and `{joints: [...], edges: [[u, v], ...]}` gives the edges explicitly (joint ids). Parts may have different sizes: the joints of all parts are concatenated into one node set with a block-diagonal graph (parts never mix), and joint attention pooling runs inside each part. The default config uses all joints for the full-body part.
* Skeleton ablation, `model_cfg.skeleton.mode`:
  * `data`: fixed graph (part topology + self loops).
  * `image` (default config): SkeletonGait heatmap convention. Joint distances are measured with the body scaled to 128 px (`canvas_height`), and a Gaussian `exp(-d²/2σ²)` with σ = 8 (`edge_sigma`) between joints of the same part is added to the part topology, giving a per-frame block-diagonal graph `[N, V, V]` (V = joints of all parts). With `edge_conf: true` the Gaussian is multiplied by `conf_i * conf_j` (as SkeletonGait++ scales each joint heatmap by its confidence), so edges of low-confidence joints fall back to the part topology. The Gaussian term is weighted per part: `A = topology + alpha * Gaussian`; `learn_alpha: true` learns `alpha` per part (softplus, initial `edge_alpha`, logged to tensorboard as `skeleton_alpha/part<i>` and printed with the final result: test phase or the last evaluation of training), `false` fixes it to `edge_alpha`.
* Fusion ablation, `model_cfg.fusion.type`: `attention` (default; SkeletonGait++ per-channel softmax weights of the two modalities) or `concat` (`[efd, skel]` → Linear(2D → D) → LayerNorm).
* Part aggregation ablation, `model_cfg.part_aggregation.type`: `partwise` (per-part Linear(D → C/8) + concat, so the temporal module sees part channel groups) or `transformer` (default config; transformer over the 8 parts + CLS, per frame). `transformer.output`: `cls` (CLS token → C), `tokens` (the 8 part tokens → per-part Linear, part channel groups as partwise) or `both` (tokens + a CLS block of `cls_dim` channels, C + cls_dim).
* `part_aggregation.out_dim` (C) is 1024 in the config (128 channels per part; 64 = 8 per part was a bottleneck). With `temporal.type: dtfpnet`, C is the number of DTFPNet graph nodes and its cost grows ~C², so use 128-256 there.
* Temporal ablation, `model_cfg.temporal.type`: `set` (default config; max over frames, GaitSet-style), `dtfpnet`, `p_dtfpnet` (the 8 parts as graph nodes; needs part channel groups, or transformer `output: both` + head global: the CLS block is set-pooled and concatenated), `phase_coupling` (part-pair cross-spectra; needs partwise + head global) or `transformer` (temporal transformer with sinusoidal positions + mean pooling). At test time DTFPNet, P-DTFPNet, phase coupling and the transformer split sequences longer than `clip_len` (default = `frames_num_fixed`) into windows (step `clip_stride`) and averages the window embeddings. Set `clip_len: null` to feed the whole sequence. This matters for DTFPNet: its DCT-GRU branch sees L frequency components, so a model trained on 30-frame clips and tested on whole sequences (up to 720 frames) gets a different input (Gait3D: Rank-1 17.1% whole sequence vs 26.2% first 30 frames only).
* Legacy configs (top-level `transformer` / `dtfpnet` keys) are converted to `part_aggregation.type: transformer` + `temporal.type: dtfpnet`, and old checkpoints (`transformer.*`, GIN `mlp`) still load.
* AMP uses `torch.autocast('cuda')` (torch >= 1.10) and `torch.amp.GradScaler` when available (torch >= 2.3, else `torch.cuda.amp.GradScaler`).
* DTFPNet is trained end-to-end. Its top-k graphs use a straight-through estimator: the forward pass is the original binary graph, and gradients flow to the graph embeddings. All parameters are used, so `find_unused_parameters: false`.
