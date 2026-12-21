# Meta-World ML1 with AD and RAD

Algorithm Distillation (AD) and Recurrent Algorithm Distillation (RAD) learn
continuous actions from PPO histories. Both models interleave state, action,
and reward tokens. RAD compresses older transitions into recurrent memory.

Run the commands below from this directory. The project pins Python 3.12 and
uses the CUDA 13.0 PyTorch index on Linux and Windows. Training uses Hugging
Face Accelerate, with BF16 and `torch.compile` enabled by default.

```bash
uv sync --locked
```

## Collect histories

The default task is `push-v3`. To run another ML1 task, change `task` in
`config/env/ml1.yaml` before collection and use the matching run names below.
The PPO settings in `config/algorithm/ppo_ml1.yaml` control collection only.

```bash
uv run python collect.py --traj-dir ./datasets_clean
```

Histories go to `datasets_clean/<task>/`, with the first ten ML1 test
instances under `test/`. Each transition records the pre-action observation,
clipped executed action, raw reward, next observation, done flag, and success.
At episode boundaries the next observation is the terminal observation.
The collector validates existing `metaworld-executed-transitions-v1` histories
and resumes missing tasks. Use a fresh directory for legacy histories.

## Train

Use the same `--traj-dir` for all stages. AD trains independently. For RAD,
pretrain the compression transformer first, then fine-tune the policy.

```bash
uv run accelerate launch train.py --config ad_ml1 --traj-dir ./datasets_clean
uv run accelerate launch train_pretrain_compression.py --config rad_ml1 --traj-dir ./datasets_clean
uv run accelerate launch train_rad.py --config rad_ml1 --traj-dir ./datasets_clean \
  --pretrain_ckpt runs/RAD-pretrain-ml1-push-v3/pretrain-final.pt
```

Model settings are in `config/model/`. Compression pretraining applies the
`pretrain` section of `rad_ml1.yaml`. The collector, AD trainer, and pretrainer
accept overrides such as `-o 'task=push-v3|mw_seed=0'`. RAD fine-tuning reads
the task and seed from the YAML files.

## Evaluate

```bash
uv run python evaluate.py --ckpt_dir runs/AD-ml1-push-v3-seed0
uv run python evaluate_rad.py --ckpt_dir runs/RAD-ml1-push-v3-seed0 --use_best
```

Both evaluators load `metaworld-sar-v1` checkpoints and run on all official
ML1 test instances by default. Use `--ckpt PATH` for a specific checkpoint
or `--use_best` to prefer `best-model.pt` when available. Add `--deterministic`
to disable sampling noise and `--eval-batch-size N` to run the first N tasks.

Rewards and successes are saved to `eval_result.npy` and `eval_success.npy`
in the run directory. Set `--eval-output-dir DIR` to keep evaluations separate.
On CUDA, `--profile-output FILE` records timing and memory for repeated runs.

## Compare RAD memory updates

The optional comparison scripts and presets use `window-open-v3` run names
and seed 0. Set that task in `config/env/ml1.yaml` and collect its histories
with the default `./datasets` root before running the comparison. Remove
`--dry-run` to launch the four variants.

```bash
uv run python scripts/run_rad_latent_update_comparison.py --gpus 0 1 2 3 --dry-run
uv run python scripts/summarize_rad_latent_update_comparison.py
```
