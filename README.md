# AD and RAD

Core code for Algorithm Distillation (AD) and Recurrent Algorithm Distillation
(RAD): source-learning history collection, policy training, compression
pretraining, and online inference.

| Folder | Environments | Source learner |
| --- | --- | --- |
| `bandit/` | Gaussian bandits with optional distractor intervals | UCB |
| `gridworld/` | Darkroom and Dark Key-to-Door | PPO |
| `metaworld/` | Meta-World ML1 continuous-control tasks | PPO |

Each folder is an independent Python project with its own `pyproject.toml` and
README. Run commands from the corresponding environment folder. Python 3.12 or
3.13 and `uv` are required for the installation commands. Training presets target
a single GPU, with a CPU fallback; the environment READMEs describe the workflow and output paths.

The workflow is: collect learning histories, train AD, pretrain the RAD compressor,
train RAD using that checkpoint, then evaluate a trained policy on online tasks.
Online inference adapts through the interaction history without parameter updates.

## References

We referenced the implementation of DICP (https://github.com/jaehyeon-son/dicp) to implement code for the project.