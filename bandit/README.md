# Bandit

UCB collection and AD/RAD training on Gaussian bandits. Each task samples fixed
arm means independently from Uniform[0, 1]; genuine rewards have standard
deviation 0.3. A distractor interval separates two phases on the same task.
Distractor actions are random, rewards are zero, and UCB does not update there.

Run these commands from this folder:

```bash
uv sync
uv run python collect.py --output datasets/delayed --tasks 10000 --validation_tasks 1000 --seed 0
uv run python train.py --config ad_short --dataset datasets/delayed --run_dir runs/ad_short --seed 0
uv run python train.py --config ad_long --dataset datasets/delayed --run_dir runs/ad_long --seed 0
uv run python train_pretrain_compression.py --dataset datasets/delayed --run_dir runs/pretrain --seed 0
uv run python train_rad.py --dataset datasets/delayed --run_dir runs/rad --seed 0 --pretrained runs/pretrain/checkpoint-0020000
```

Model presets are in `config/model/`; environment and UCB settings are in
`config/env/` and `config/algorithm/`. Relative paths resolve within this folder.
For collection without distractors, pass `--env adversarial_bandit` consistently
to collection, training, and evaluation. Collection writes HDF5 histories and
JSON task manifests; existing nonempty collection directories are rejected.

Training writes `runs/<name>/checkpoint-NNNNNNN/` and `latest.json`, which records
the newest checkpoint. Pretraining runs for 20,000 updates by default. Use the
actual checkpoint number if changing the budget. Training accepts `--steps`,
`--batch_size`, `--cpu`, `--mixed_precision no`, and `--threads` for small runs;
`--resume <checkpoint-directory>` restores training state.

Evaluate one trained checkpoint, using the number recorded in `latest.json`:

```bash
uv run python evaluate.py --checkpoint runs/ad_short/checkpoint-0050000 --output results/ad_short --tasks 100 --device cpu
uv run python evaluate_rad.py --checkpoint runs/rad/checkpoint-0100000 --output results/rad --tasks 100 --device cpu
```

Both evaluation entrypoints load AD or RAD checkpoints and run online inference.
They write task manifests, per-task returns/regret, and aggregate JSON metrics.
Use `--delay N` to choose one distractor length and `--greedy` for greedy actions.
Use a fresh output directory. CUDA execution uses `--device cuda`; GPU training
requires a CUDA-enabled PyTorch installation appropriate for the machine.

Training uses native PyTorch on one GPU, or CPU when CUDA is unavailable.
Pass `--cpu` to force CPU training (FP32). To select a GPU, set
`CUDA_VISIBLE_DEVICES` before running the command.

Native training checkpoints include optimizer, scheduler, gradient-scaler, and
random-number-generator state in `training-state.pt`. Full resume requires this
format; older `model.pt` files still work for evaluation and compressor
initialization with `--pretrained`. Gradient accumulation remains configurable
with `gradient_accumulation_steps`.
