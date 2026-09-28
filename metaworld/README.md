# Meta-World

PPO history collection and AD/RAD training for Meta-World ML1. Policies use
continuous actions and interleaved state/action/reward tokens. Run commands from
this folder with Python 3.12 or 3.13:

```bash
uv sync
uv run python collect.py
uv run python train.py --config ad_ml1
uv run python train_pretrain_compression.py --config rad_ml1
uv run python train_rad.py --config rad_ml1 --pretrain_ckpt runs/RAD-pretrain-ml1-hammer-v3/pretrain-final.pt
uv run python evaluate.py --ckpt_dir runs/AD-ml1-hammer-v3-seed0 --use_best
uv run python evaluate_rad.py --ckpt_dir runs/RAD-ml1-hammer-v3-seed0 --use_best
```

The supplied task is `hammer-v3`, configured in `config/env/ml1.yaml`. Edit this
file to select another ML1 task and use matching run paths in the commands.
Collection settings are in `config/algorithm/ppo_ml1.yaml`; AD/RAD architecture,
training budgets, and compression pretraining settings are in `config/model/`.

Training presets target CUDA GPUs and use mixed precision. Install a CUDA-enabled
PyTorch build appropriate for the machine before full training. Meta-World also
requires a working MuJoCo runtime; on headless Linux, rendering may require
`MUJOCO_GL=egl`. Rendering is not required for the supplied state-based policies.

Collection writes `datasets/<task>/`, with ML1 test histories in its `test/`
subdirectory. Training writes resolved configuration and checkpoints under
`runs/`. Compression pretraining produces `pretrain-final.pt`; pass that path
explicitly to RAD training. AD and pretraining accept `--override 'key=value'`
(separate multiple overrides with `|`).

Evaluation uses the official ML1 test tasks and saves NumPy results in the run
directory. `--use_best` requests `best-model.pt`; omit it to select the latest
numbered checkpoint. Checkpoints use the `metaworld-sar-v1` format. Inference
accumulates history and recurrent RAD memory without updating model parameters.

Training uses native PyTorch on one GPU, or CPU when CUDA is unavailable.
Pass `--cpu` to force CPU training (FP32). To select a GPU, set
`CUDA_VISIBLE_DEVICES` before running the command.
