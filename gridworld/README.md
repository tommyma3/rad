# Gridworld

PPO history collection and AD/RAD training for Darkroom and Dark Key-to-Door
(DKTD). Run commands from this folder. Install with Python 3.12 or 3.13:

```bash
uv sync
```

Training presets use CUDA and mixed precision. Install a CUDA-enabled PyTorch
build appropriate for the machine before running full training. PPO collection
is controlled by `config/algorithm/`; model budgets are in `config/model/`.

Darkroom workflow:

```bash
uv run python collect.py --env darkroom
uv run python train.py --env darkroom --config ad_dr
uv run python train_pretrain_compression.py --env darkroom --config rad_dr
uv run python train_rad.py --env darkroom --config rad_dr --pretrain_ckpt runs/RAD-pretrain-darkroom-seed0/pretrain-final.pt
uv run python evaluate.py --ckpt_dir runs/AD-darkroom-seed0 --use_best
uv run python evaluate_rad.py --ckpt_dir runs/RAD-darkroom-seed0 --use_best
```

DKTD workflow:

```bash
uv run python collect.py --env dktd
uv run python train.py --env dktd --config ad_dktd
uv run python train_pretrain_compression.py --env dktd --config rad_dktd
uv run python train_rad.py --env dktd --config rad_dktd --pretrain_ckpt runs/RAD-pretrain-dktd-seed2/pretrain-final.pt
uv run python evaluate.py --ckpt_dir runs/AD-dktd-seed2 --use_best
uv run python evaluate_rad.py --ckpt_dir runs/RAD-dktd-seed2 --use_best
```

Histories are written under `datasets/`, checkpoints and resolved configuration
under `runs/`, and evaluation arrays as `eval_result.npy` in the selected run.
`--use_best` requests `best-model.pt`; without it evaluation selects the latest
numbered checkpoint. RAD training and pretraining support `--steps`,
`--batch_size`, `--num_workers`, `--cpu`, and `--no_compile` for small checks.


Training uses native PyTorch on one GPU, or CPU when CUDA is unavailable.
Pass `--cpu` to force CPU training (FP32). To select a GPU, set
`CUDA_VISIBLE_DEVICES` before running the command.
