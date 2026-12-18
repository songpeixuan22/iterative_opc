# Differentiable RF SFT on paired PNGs

The SFT entry point is `python -m ilt_flowdps.training.sft`; the complete JSON
configurations are `ilt_flowdps/configs/sft.example.json` (final supervision) and
`ilt_flowdps/configs/sft.late-tv.example.json` (late-TV supervision). Data/output
paths are unset until the cloud locations are known. Both examples use **15 fixed
NFE and 10 Proxy-TV Adam updates per NFE**, for 150 optical gradient updates.
They train the **existing unconditional RF** through the full rollout, with the
frozen Proxy as a differentiable optical model. It does not add a conditional input channel.
The original inference path remains gradient-disabled by default.

The two directories have different roles:

| Directory / batch field | Meaning and encoding |
| --- | --- |
| `mask_dir` / `image` | TV-optimized reference mask, black=-1 / white=+1, float32 `[B,1,H,W]` |
| `target_dir` / `target` | Desired layout (not aerial intensity), black feature=1 / white background=0, float32 `[B,1,H,W]` |
| `sample_id` | Matching numeric ID, normalized without leading zeros (e.g. `8`) |
| `mask_path`, `target_path` | Source PNG paths for inspection |

SFT and the data inspector default to `pairing="number"`: both directories
directly contain PNGs such as `target_dir/layout_00008.png` and
`mask_dir/mask_00008.png`. The final numeric part of the filename is the pair
key; prefixes need not match, and `mask_8.png` also matches `layout_00008.png`.
Pairs are sorted numerically. `layout_00008.png` never pairs with `mask_00011.png`
just because they occupy the same position in directory listings. Every PNG
must have a partner; duplicate IDs, missing partners or filenames without a
final numeric ID raise errors. Preflight prints examples of the actual pairs.

Numeric pairing reads only PNGs directly in each directory. The previous
recursive same-relative-path behavior remains available via
`--pairing relative_path` / `"pairing": "relative_path"`. Direct Python calls to
`PairedPngDataset` retain that earlier default for API compatibility; pass
`pairing="number"` to use the cloud naming convention.

Non-binary pixels, color/16-bit PNGs and incorrect dimensions raise errors.
There is no implicit resizing, interpolation, augmentation or rewrite of source
data. Both inputs must be binary grayscale PNGs with black features and white
background. The standalone data inspector additionally offers explicit filename
suffix removal and antialiased target support. Pairing mode and normalized IDs
enter the data fingerprint/resume contract; changing the pairing protocol
requires a new run rather than silently reusing an old split/checkpoint.

The teacher mask is the TV result; the target layout remains the optical label.
For each target `y`, SFT starts from fresh Gaussian noise and minimizes
`L(mask) = mean(w * (soft_resist(Proxy(mask), tau, final_resist_beta) - y)^2)
+ teacher_weight * mean((mask - m_TV)^2)
+ printed_gradient_weight * L_printed_grad`.
For `p = soft_resist(Proxy(mask), tau, final_resist_beta)`, the added edge term is
`L_printed_grad = 0.5 * (mean((Dx(p)-Dx(y))^2) + mean((Dy(p)-Dy(y))^2))`.
Dx/Dy are signed one-pixel forward differences using valid neighbors only,
without wrapping or padding. Both p and y are feature-high [0,1] images. This
matches printed edge locations/directions to the target; it is not computed
on the mask or on thresholded prints. The gradient term has no extra boundary
weight map. Gradients pass through soft resist, frozen Proxy, the differentiable
solver and RF. It reuses the existing supervised print, adding no RF/Proxy forwards.

`printed_gradient_weight` defaults to **0** in the Python API and omitted old
JSON configurations, preserving the original loss. Both current examples set
it to **0.1** as an unvalidated starting value. Override it with
`--printed-gradient-weight 0.1` when using an existing cloud JSON; 0 disables it.
Final mode applies it once at the final mask; late-TV mode averages it over the
same selected pre-noise TV endpoints as the optical and teacher losses.
Training/validation history and terminal logs record the unweighted
`printed_gradient_loss`; when disabled this diagnostic is 0 and is not computed.
The weight and active difference-operator definition enter the training contract.
Keep `training/losses.py` together with the updated `training/sft.py` when uploading
code to the cloud. Inference budgets and the inner Proxy-TV objective are unchanged.

The two example files retain the user's `teacher_weight=0.1` and outer RF
`learning_rate=1e-4`; these are not validated stability settings. The Python API
still defaults to teacher weight 0 and RF learning rate 1e-5.

`supervision_mode="final"` supervises only the final rollout mask.
`supervision_mode="late-tv"` supervises each TV-refined **clean endpoint** when
RF evaluation time `t=k/N >= supervision_start_time` (default 0.5), before
recombining with the noise coordinate. It requires `inner_solver="proxy-tv"`.
Losses across selected endpoints are averaged, not summed; there is no extra
final-only term in late-TV mode. For N=15, the selected evaluations are steps
9 through 15 (`t=8/15` through `14/15`), giving seven equally weighted losses.
The endpoint supervision uses soft masks/resist; hard thresholding is only for
candidate ranking and validation. The RF schedule remains noise-to-data t=0->1;
this FlowDPS bridge reuses its noise coordinate, not a fresh pCN draw.

`inner_solver="proxy-tv"` replaces FlowDPS's guided gradient inner loop with a
functional version of standalone PixelILT Adam. Each NFE resets Adam moments
and restarts its 10-step schedule: LR 0.08->0.002, filtered logits sigma 10px,
border 0, mask beta 1.8->10, resist beta 8->40, first-30% continuation, TV 0.01,
binary 0.001, area 0.08, boundary weight 3/radius 8, gradient clip 5. It runs the
full requested inner steps without early stopping. Candidate hard-print IoU is
checked at the first/last updates and every 10 steps; the original endpoint is
candidate step 0. The selected corresponding **soft** mask feeds the next RF
bridge. The candidate choice is discrete; gradients follow the selected soft
branch, not the hard IoU. Inner settings are saved in the training contract.
The outer RF Adam LR and gradient clip are separate from this inner Adam.
`dps_scale`, `max_guidance_rms`, and `min_clean_weight` have no effect with the
Proxy-TV solver. They remain active with `inner_solver="flowdps"`, which keeps
the original guided-gradient algorithm for backward-compatible configurations.

Only RF parameters are optimized. Full gradients pass through RF forwards and
functional Adam, including optical input Hessian-vector products; neither the
trajectory nor the selected soft endpoint is detached during training.
`checkpoint_prior=true` recomputes RF activations during backward to reduce
memory. Recomputed training forwards are not counted as deployment NFE.

Training uses differentiable soft masks/resist. Validation also prints the
thresholded hard mask and reports hard feature IoU, so the soft/hard gap is
visible. Neither this surrogate loss nor the current Proxy establishes true
manufacturing accuracy. Strict Proxy fingerprint loading is the default.
`allow_proxy_basis_mismatch=true` is an explicit experimental bypass, and both
fingerprints plus the optical configuration are saved in the training contract.

Run **CPU-only data preflight**, without a checkpoint or inference budget:

```bash
bash ilt_flowdps/run_sft.sh \
  --config ilt_flowdps/configs/sft.example.json \
  --mask-dir /path/to/tv_masks \
  --target-dir /path/to/target_layouts \
  --check-data
```

The wrapper uses the already activated Python >=3.10 environment and the
packages installed from this repository. It does not install dependencies or
source a machine-specific activation script. The SFT modules do not import CT code.

Before training, fill the data directories and `output_dir` in a copy of the
chosen example. Both examples now specify `flow_steps=15`, `inner_steps=10`,
`max_nfe=15` and `max_optical_updates=150`; these are fixed counts, not a random
budget sampler. The Python API still rejects an unset `flow_steps`. For example,
after assigning shell variables to real paths and the chosen rollout length:

```bash
bash ilt_flowdps/run_sft.sh \
  --config /path/to/sft.json \
  --mask-dir "$MASK_DIR" --target-dir "$TARGET_DIR" \
  --output-dir "$OUTPUT_DIR" --flow-steps "$FLOW_STEPS"
```

This second command starts training; it has not been run as part of code
implementation. Full-size training memory and quality depend on the selected budget and hardware.
Full rollout differentiation is substantially more expensive than ordinary
inference, even with checkpointing, so cloud startup needs a small chosen-budget
smoke first. The trainer uses FP32 on one selected device. The loader batch is
processed as serial individual samples, and accumulation averages by the actual
number of samples, including a partial last batch. These portable entry points retain environment thread settings and do not
apply a machine-specific GPU-name, power-cap or pacing policy. Run one selected
GPU and measure deployment speed serially on an otherwise idle device.

The reserved `inference_budget` schema has optional `max_nfe`,
`max_optical_updates` and `max_cg_iterations` fields. Configured caps are checked
against `flow_steps` and `flow_steps * inner_steps`. ILT FlowDPS has no CG, so a
positive CG cap is rejected rather than silently ignored. No NFE/CG reward or
learned stop policy is implemented in SFT. Final scoring forwards and training
backward recomputation are additional costs beyond the inference rollout budget.

All CLI overrides are shown by `--help`: `--config`, `--mask-dir`, `--target-dir`,
`--output-dir`, `--rf-checkpoint`, `--device`, `--pairing`, `--flow-steps`, `--max-updates`,
`--supervision-mode`, `--printed-gradient-weight`, `--resume` and `--check-data`. The two modes must use separate
output directories. Switching solver or supervision mode requires a new run;
resume rejects a different numerical or selection contract. All other numerical controls are in the complete
example JSON, including learning rate, EMA, clipping, batch/accumulation, split,
seed, guidance settings, teacher/printed-gradient weights, Proxy loading and logging intervals.

Outputs include `run_config.json` (data content hash, exact split IDs, optics and
source checkpoint SHA-256), `history.jsonl`, `run_status.json`, `latest.pt` and
`best.pt`. The split is a fixed seed=42 random sample split with 5% held out by
default. This is a held-out **SFT** split; it does not prove absence from prior
RF pretraining. Both modes select `best.pt` by **maximum EMA validation hard
feature IoU**: threshold the final mask at 0.5, print with Proxy and its hard
resist threshold, and compare to the target layout. Validation SFT/optical/gradient losses
are still logged but do not select the checkpoint. With validation disabled,
selection falls back to minimum training-group SFT loss and is labeled in run
config. Checkpoints save `best_score` and `selection_metric`; older checkpoints
with a different selection contract cannot be resumed silently.

`max_updates=1000` counts actual RF optimizer steps, not RF NFE, inner Adam
updates, samples in the directory, or epochs. All matched PNG pairs are included;
there is no implicit first-N-file subset. A seeded permutation reserves about 5%
for validation (floor, at least one when enabled), with all remaining IDs used
for training. Training order reshuffles each epoch with seed+epoch; each draw
gets fresh Gaussian noise. With batch=1 and accumulation=1, 1000 updates use
1000 sample draws, repeating epochs if the training split is smaller. Increasing
batch/accumulation averages more samples per optimizer update, including the
partial last group. For 10,000 pairs, 500 are validation and 9,500 are training;
1000 updates cover only part of the first epoch under the current batch setting.

`--resume /path/to/output/latest.pt` restores raw model, EMA, optimizer, exact
data position and RNG state. It must use the same output directory and data
content/numerical contract. A changed learning rate, split, rollout, loss weight or optics
is rejected; exact RNG resume stays on the same CPU/CUDA type and platform.
Old checkpoints without printed_gradient_weight can resume only with weight 0,
retaining their original saved contract for evaluation compatibility. To enable
the new loss from an old best.pt, start a fresh output directory with
`--rf-checkpoint /path/to/old/best.pt --printed-gradient-weight 0.1` rather than
using --resume. This initializes network weights without restoring optimizer state.
`max_updates` may be increased. Only completed optimizer updates
are checkpointed; failures preserve logs and partial artifacts and mark the run
failed/interrupted. Each resume writes a new `history-resume-STEP-TIMESTAMP.jsonl`,
preserving the previous history even if some updates after the checkpoint must
be replayed. The filename identifies the resumed checkpoint step.

SFT checkpoints keep `stage=rf` and the unchanged network architecture, with
`training_phase=sft_flowdps` and an explicit SFT contract. They can be loaded by
the existing `load_prior`/benchmark without overwriting the pretrained checkpoint.
Their `step` counts SFT optimizer updates and is not the original pretraining step.
