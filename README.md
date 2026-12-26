# ActionSketch

## Structure

```text
ActionSketch/
├── mmadavla/
├── planner/
├── actionsketch/
├── baselines/
├── scripts/
└── configs/
```

## Setup

```bash
bash scripts/setup_uv.sh
```

```bash
export CALVIN_ENV_DIR=/path/to/calvin/calvin_env
export CALVIN_MODELS_DIR=/path/to/calvin/calvin_models
export CALVIN_VAL_DIR=/path/to/calvin/validation
export ACTIONSKETCH_MAGVIT_DIR=checkpoints/magvitv2
export ACTIONSKETCH_TOKENIZER_DIR=checkpoints/MMaDA-8B-Base
export ACTIONSKETCH_DINOV3_DIR=models/dinov3
export ACTIONSKETCH_PLANNER_CKPT=runs/planner_calvin_ft/exports/epoch-2
export ACTIONSKETCH_CALVIN_MANIFEST=data/calvin/manifest.json
export ACTIONSKETCH_CALVIN_STATS=data/calvin/CALVIN_ABC.json
export ACTIONSKETCH_STAGE3_DIR=data/calvin/stage3
export ACTIONSKETCH_PARENTS_ARROW=data/calvin/stage3/parents-0000.arrow
export ACTIONSKETCH_VQ_CACHE_DIR=data/calvin/vq_cache
export ACTIONSKETCH_SEQUENCES_JSON=data/calvin/sequences_original1000.json
```

## Turnkey Pipeline

Supports single-node 8-GPU (`local`), single-node 16-GPU (automatic dual 8-GPU slots), and multi-node 2x8-GPU (`global`) shared-filesystem execution. Pre-fetch datasets and checkpoints on an online node, provision `uv` environments on the shared filesystem, and run training completely offline on compute nodes:

```bash
bash scripts/download_data.sh
bash scripts/setup_uv.sh
bash scripts/run_pipeline.sh global
```

## Pipeline

### 0. Raw CALVIN ABC Data Preparation

```bash
torchrun --nproc_per_node=8 scripts/prepare_calvin_data.py \
  --raw-training-dir /path/to/calvin_dataset/training \
  --magvit-dir checkpoints/magvitv2 \
  --out-dir data/calvin
```

### 1. Discrete Planner CALVIN Fine-Tuning

```bash
python -m planner.build_calvin_cache \
  --preset configs/planner_calvin_ft_v1_ep2.json

torchrun --nproc_per_node=8 -m planner.train_calvin_ft \
  --preset configs/planner_calvin_ft_v1_ep2.json \
  --output runs/planner_calvin_ft
```

```bash
python -m planner.eval_calvin_planner \
  --checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --decode-mode 1step_direct \
  --num-chains 1000 \
  --num-workers 8 \
  --output runs/eval_planner
```

### 2. Stage 0: Planner Prior Cache

```bash
torchrun --nproc_per_node=8 scripts/build_planner_cache.py \
  --planner-checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --dino-dir models/dinov3 \
  --out-dir data/calvin/planner_cache \
  --batch-size 32
```

### 3. Stage 1: Posterior Lifter (`T_tok`) and `u_D` Cache

```bash
torchrun --nproc_per_node=8 scripts/prepare_ttok_cache.py \
  --planner-checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --dino-dir models/dinov3 \
  --ref-cache-dir data/calvin/planner_cache \
  --ttok-kernels 4 \
  --force-ttok-k 4 \
  --eval-windows 0 \
  --out-dir runs/stage1_assets \
  --uD-batch 32
```

### 4. Stage 2: Paired Bridge-Flow Training

| Variant | Split / Schedule | Backbone (`L / dA / fF / fA`) | Target Space | Lambda Conditioning | Diagonal Schedule |
|---|---|---|---|---|---|
| `af_v3_17000` | `full` / `17,000` steps | `5 / 512 / 1280 / 1536` | `aff6_unclipped` (`sigma_a=unclipped_full`) | `[0.5, 1.0]` (`p_full=0.4`) + `bell_log2` | `70%` uniform diag + `30%` ODE diag (`10/5` dual horizon) |
| `af_v3_ep3` | `full` / 3 ep (`20,928` steps) | `5 / 512 / 1280 / 1536` | `aff6_unclipped` (`sigma_a=unclipped_full`) | `[0.5, 1.0]` (`p_full=0.4`) + `bell_log2` | `70%` uniform diag + `30%` ODE diag (`10/5` dual horizon) |
| `af_v3_eef015` | `full` / 3 ep (`eef_drop=0.15`) | `5 / 512 / 1280 / 1536` | `aff6_unclipped` (`sigma_a=unclipped_full`) | `[0.5, 1.0]` (`p_full=0.4`) + `bell_log2` | `70%` uniform diag + `30%` ODE diag (`10/5` dual horizon) |

```bash
torchrun --nproc_per_node=8 scripts/train_af.py \
  --stage1-dir runs/stage1_assets \
  --ref-cache-dir data/calvin/planner_cache \
  --planner-checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --dino-dir models/dinov3 \
  --split full \
  --epochs 3 \
  --batch-size 16 \
  --lr 1e-4 \
  --min-lr 2e-5 \
  --warmup-steps 1000 \
  --p-pair0 0.50 \
  --p-diag 0.30 \
  --uniform-diag-prob 0.70 \
  --snr-diag-prob 0.0 \
  --route-mode route1_ttok \
  --dual-horizon-10-5 1 \
  --num-layers 5 \
  --d-action 512 \
  --ffn-future 1280 \
  --ffn-action 1536 \
  --action-target-mode aff6_unclipped \
  --sigma-a-mode unclipped_full \
  --action-lambda-mode wide_u_pos_v87 \
  --action-lambda-min 0.5 \
  --action-lambda-max 1.0 \
  --action-lambda-full-prob 0.40 \
  --action-lambda-emb-mode bell_log2 \
  --future-lambda-cond 1 \
  --use-future-intent-kv 1 \
  --action-loss-scale-mode two_sa_lambda_ref \
  --pad-static 10 \
  --pad-wrist 4 \
  --photometric-prob 0.0 \
  --deterministic-train 1 \
  --sdpa-backend math \
  --dino-compile-train 0 \
  --fused-adamw 0 \
  --out-dir runs/actionsketch_af_v3_ep3
```

Pass `--deterministic-train 0 --sdpa-backend default --dino-compile-train 1 --fused-adamw 1` to opt into faster non-deterministic training.

### 5. Stage 3: Dual-Phase Gripper Refiner Training (U3-Online)

```bash
torchrun --nproc_per_node=8 scripts/train_gripper.py \
  --af-checkpoint runs/actionsketch_af_v3_ep3/checkpoints/ckpt_step_020928.pt \
  --stage1-dir runs/stage1_assets \
  --ref-cache-dir data/calvin/planner_cache \
  --planner-checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --dino-dir models/dinov3 \
  --u3-online 1 \
  --pad-static 10 \
  --pad-wrist 4 \
  --photometric-prob 0.0 \
  --use-proprio-width 0 \
  --alpha-aug-mode online_range \
  --split full \
  --allow-full-split-diag 1 \
  --epochs 2 \
  --refine-p0 1 \
  --refine-p5 1 \
  --res-alpha-p0 0.35 \
  --res-alpha-p5 1.0 \
  --deterministic-train 1 \
  --out-dir runs/actionsketch_gripper_v2
```

### 6. CALVIN Evaluation

```bash
python scripts/eval_calvin.py \
  --checkpoint runs/actionsketch_af_v3_ep3/checkpoints/ckpt_step_020928.pt \
  --planner-checkpoint runs/planner_calvin_ft/exports/epoch-2 \
  --dino-dir models/dinov3 \
  --sequences-json data/calvin/sequences_original1000.json \
  --ode-grid k4_front \
  --refine-p0 1 \
  --refine-p5 1 \
  --res-alpha-p0 0.35 \
  --res-alpha-p5 1.0 \
  --gripper-checkpoint runs/actionsketch_gripper_v2/checkpoints/gripper_v2_step_013952.pt \
  --gripper-decode-mode dp \
  --gripper-dp-margin 0.5 \
  --gripper-tau-g 4.0 \
  --num-chains 1000 \
  --num-workers 8 \
  --output runs/eval_actionsketch
```

### 7. Comparison Baselines and Extended Benchmarks (`baselines/`)

The `baselines/` directory contains isolated evaluation and reproduction harnesses for related-work comparison baselines (`SPINDLE`, `A2C2`, `CSDW`, `SPACE`, `VLA-Cmd`, `VLA-Motion`, and a dual-rate Qwen3-VL / VLAct residual refinement baseline) on the MimicGen-12 (12 manipulation tasks) and RoboCasa v0.2 (24 atomic kitchen tasks) benchmarks.

Because MimicGen-12 (`mujoco==2.3.2`) and RoboCasa v0.2 (`mujoco==3.2.6`, `numpy==1.23.3`) require simulator dependencies incompatible with CALVIN's PyBullet environment, `baselines/` manages dedicated `uv` environments (`.venv_train`, `.venv_mg`, `.venv_rc`) that reuse the shared `.uv_python` runtime without modifying host CUDA installations.

- **Environment provisioning**: Automatically installed by `bash scripts/setup_uv.sh` (`SETUP_BASELINES=1`; set `SETUP_BASELINES=0` for CALVIN-only setup). Both ActionSketch and `baselines/` include `swanlab>=0.5.0`; export `SWANLAB_API_KEY` (via cluster-local gitignored `build/setup_env.sh` or `.env.swanlab`) for online tracking, with automatic fast fallback to `SWANLAB_MODE=offline` (`swanlog/`) when unauthenticated or unreachable.
- **Turnkey execution**: `bash scripts/run_pipeline.sh` runs `baselines/` first by default (`PIPELINE_ORDER=baselines_first`, automatically entering zero-EGL `--train-only --candidates all --include-offline-calib-ablation` when hardware NVIDIA EGL is unavailable and pre-materialized packs or `packs_v63` archives are present, training 1 slow seed and 3 primary fast seeds across all 12 MimicGen tasks + RC24 with 120,000 RC24 fast steps), followed by ActionSketch (`RUN_ACTIONSKETCH=1`, `ALLOW_P5ONLY_FALLBACK=0`). Run `bash scripts/run_baselines.sh` for baselines only, or set `PIPELINE_ORDER=actionsketch_first` / `RUN_BASELINES=0` for CALVIN only.
- **Deferred single-GPU evaluation**: Run `bash baselines/scripts/run_pipeline.sh --eval-deferred --gpus 1 ...` for baselines and `ACTIONSKETCH_TRAIN_ONLY_NO_EGL=0 ACTIONSKETCH_EVAL_DEFERRED=1 RUN_BASELINES=0 NUM_GPUS=1 bash scripts/run_pipeline.sh local` for ActionSketch on an EGL-capable GPU node.
- **Standalone inspection**: `bash baselines/scripts/run_pipeline.sh --gpus 0 --rc-mode rc24 --plan`.
