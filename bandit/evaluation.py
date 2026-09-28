"""Online AD/RAD inference on independently sampled bandit tasks."""

import argparse
from pathlib import Path
import numpy as np
import torch
from .env import BanditTask, make_manifest
from .rollout import generate_history
from .training import load_checkpoint
from .utils import SCHEMA, file_digest, get_config, project_path, write_json


class ModelPolicy:
    def __init__(self, model, seed=0, sample=True):
        self.model = model.eval()
        self.rng = np.random.default_rng(seed)
        self.sample = sample
        self.reset()

    def reset(self):
        self.state = self.model.new_state()

    @property
    def compression_count(self):
        return self.state["compression_count"]

    @property
    def recent_steps(self):
        recent = self.state["recent"]
        return 0 if recent is None else recent.shape[1] // 3

    @torch.inference_mode()
    def action(self, observation):
        observation = torch.tensor([observation], device=self.model.device)
        logits = self.model.query_logits(self.state, observation)[0].float()
        if not self.sample:
            return int(logits.argmax())
        probabilities = logits.softmax(-1).cpu().numpy().astype(np.float64)
        probabilities /= probabilities.sum()
        return int(self.rng.choice(len(probabilities), p=probabilities))

    @torch.inference_mode()
    def observe(self, observation, action, reward):
        tensors = [
            torch.tensor([[value]], device=self.model.device)
            for value in (observation, action, reward)
        ]
        tokens = self.model.embed_transitions(*tensors)
        self.model.ingest(self.state, tokens)


def make_eval_manifest(seed, tasks, distributions, config):
    if list(distributions) != ["uniform"]:
        raise ValueError("Gaussian tasks use only independently uniform arm means")
    result = []
    for distribution in distributions:
        distribution_id = 0
        root = np.random.SeedSequence([seed, 71933, distribution_id])
        task_root, rollout_root = root.spawn(2)
        manifest = make_manifest(
            int(task_root.generate_state(1, dtype=np.uint64)[0]),
            tasks,
            distribution,
            config["num_arms"],
            f"eval-{distribution}",
            reward_std=config["reward_std"],
        )
        for task, rollout_seed in zip(manifest, rollout_root.spawn(tasks)):
            seeds = [
                int(s.generate_state(1, dtype=np.uint64)[0])
                for s in rollout_seed.spawn(4)
            ]
            result.append(
                {
                    "task": task.to_dict(),
                    "reward_seed": seeds[0],
                    "learner_seed": seeds[1],
                    "distractor_seed": seeds[2],
                    "policy_seed": seeds[3],
                }
            )
    return {
        "schema": SCHEMA,
        "seed": seed,
        "tasks_per_distribution": tasks,
        "distributions": distributions,
        "num_arms": config["num_arms"],
        "reward_std": config["reward_std"],
        "records": result,
    }


def rollout_metrics(task, history, pre_steps):
    genuine = history["loss_mask"]
    rewards = history["rewards"][genuine].astype(float)
    actions = history["actions"][genuine]
    means = np.asarray(task.means)
    regret = means.max() - means[actions]
    post = rewards[pre_steps:]
    first_sequence_index = int(np.flatnonzero(genuine)[pre_steps])
    metrics = {
        "pre_return": float(rewards[:pre_steps].sum()),
        "post_return": float(post.sum()),
        "post_regret": float(regret[pre_steps:].sum()),
        "first_optimal": float(means[actions[pre_steps]] == means.max()),
        "first_regret": float(regret[pre_steps]),
        "first_post_compressions": int(
            history["compression_events"][first_sequence_index]
        ),
        "first_post_recent_steps": int(history["recent_steps"][first_sequence_index]),
        "reward_curve": rewards.tolist(),
        "regret_curve": regret.tolist(),
    }
    for count in (1, 5, 10):
        metrics[f"first_{count}_return"] = float(post[:count].sum())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env", default="delayed_adversarial_bandit")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--delay", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if (
        args.tasks < 1
        or args.threads < 1
        or (args.delay is not None and args.delay < 0)
    ):
        parser.error("tasks and threads must be positive; delay must be nonnegative")
    torch.set_num_threads(args.threads)
    config = get_config(f"config/env/{args.env}.yaml")
    config.update(get_config("config/algorithm/ucb.yaml"))
    checkpoint = project_path(args.checkpoint)
    model, payload = load_checkpoint(checkpoint, args.device)
    if payload["phase"] != "distill" or model.num_arms != config["num_arms"]:
        raise ValueError(
            "Inference requires a distilled policy with matching action space"
        )
    model.requires_grad_(False)
    output = project_path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = make_eval_manifest(args.seed, args.tasks, ["uniform"], config)
    delay = config["train_delays"][0] if args.delay is None else args.delay
    rows = []
    for record in manifest["records"]:
        task = BanditTask.from_dict(record["task"])
        policy = ModelPolicy(model, record["policy_seed"], sample=not args.greedy)
        history, _ = generate_history(
            task,
            policy=policy,
            delay=delay,
            pre_steps=config["pre_steps"],
            post_steps=config["post_steps"],
            exploration_coefficient=config["exploration_coefficient"],
            **{
                key: record[key]
                for key in ("reward_seed", "learner_seed", "distractor_seed")
            },
        )
        rows.append(
            {
                "task_id": task.task_id,
                **rollout_metrics(task, history, config["pre_steps"]),
            }
        )
    metrics = [
        "pre_return",
        "post_return",
        "post_regret",
        "first_optimal",
        "first_regret",
    ]
    summary = {key: float(np.mean([row[key] for row in rows])) for key in metrics}
    model_file = checkpoint / "model.pt" if checkpoint.is_dir() else checkpoint
    write_json(output / "manifest.json", manifest)
    write_json(output / "rollouts.json", rows)
    write_json(output / "summary.json", summary)
    write_json(
        output / "evaluation.json",
        {
            "schema": SCHEMA,
            "config": config,
            "delay": delay,
            "checkpoint_sha256": file_digest(model_file),
            "step": payload["step"],
            "seed": args.seed,
            "tasks": args.tasks,
            "sample_actions": not args.greedy,
        },
    )
    print(summary)
