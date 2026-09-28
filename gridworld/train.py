"""
Training script for Algorithm Distillation (AD).

This script trains the original AD model with decoder-only transformer.
Supports single-GPU and CPU training with PyTorch.

Usage:
    python train.py

Pass --cpu to train on CPU.
"""

from datetime import datetime
import os
import os.path as path
from glob import glob

from utils import set_seed

import argparse
import yaml
import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter

from dataset import ADDataset
from env import SAMPLE_ENVIRONMENT
from model import MODEL
from utils import (
    checkpoint_state_dict,
    configure_torch_runtime,
    get_config,
    get_data_loader,
    log_in_context,
    maybe_compile_model,
    next_dataloader,
    normalize_compiled_state_dict,
)
from transformers import get_cosine_schedule_with_warmup

import multiprocessing
from tqdm import tqdm
from stable_baselines3.common.vec_env import DummyVecEnv

from env import make_env

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="ad_dr",
        help="Model config name (without .yaml extension)",
    )
    parser.add_argument(
        "--env", type=str, default="darkroom", help="Environment name: darkroom or dktd"
    )
    parser.add_argument("--cpu", action="store_true", help="Train on CPU")
    args = parser.parse_args()

    # Determine config files based on environment
    env_config_map = {
        "darkroom": ("darkroom", "ppo_darkroom"),
        "dktd": ("dktd", "ppo_dktd"),
    }
    if args.env not in env_config_map:
        raise ValueError(f"Unknown environment: {args.env}")
    env_cfg, alg_cfg = env_config_map[args.env]

    config = get_config(f"./config/env/{env_cfg}.yaml")
    config.update(get_config(f"./config/algorithm/{alg_cfg}.yaml"))
    config.update(get_config(f"./config/model/{args.config}.yaml"))

    # Set seed for reproducibility
    set_seed(config.get("seed", 42))

    log_dir = path.join(
        "./runs", f"{config['model']}-{config['env']}-seed{config['env_split_seed']}"
    )

    config["log_dir"] = log_dir
    config_save_path = path.join(config["log_dir"], "config.yaml")

    config["traj_dir"] = "./datasets"
    config.setdefault("mixed_precision", "fp16")
    configure_torch_runtime(config)

    config["device"] = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if config["device"].type == "cpu":
        config["mixed_precision"] = "no"
        config["torch_compile"] = False
    if config["mixed_precision"] not in ("no", "fp16", "bf16"):
        raise ValueError("mixed_precision must be no, fp16, or bf16")
    if config.get("gradient_accumulation_steps", 1) != 1:
        raise ValueError("This trainer requires gradient_accumulation_steps=1")
    scaler = torch.amp.GradScaler("cuda", enabled=config["mixed_precision"] == "fp16")

    try:
        # Try to open config file to bypass NFS cache
        with open(config_save_path, "r") as f:
            f.read(1)
            config_exists = True
    except FileNotFoundError:
        config_exists = False

    if config_exists:
        print(f"WARNING: {log_dir} already exists. Skipping...")
        exit(0)

    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir, flush_secs=15)
    print(f"Using Device: {config['device']}")

    model_name = config["model"]
    model = MODEL[model_name](config).to(config["device"])

    load_start_time = datetime.now()
    print(f"Data loading started at {load_start_time}")

    train_dataset = ADDataset(
        config,
        config["traj_dir"],
        "train",
        config["train_n_stream"],
        config["train_source_timesteps"],
    )
    test_dataset = ADDataset(
        config, config["traj_dir"], "test", 1, config["train_source_timesteps"]
    )

    train_dataloader = get_data_loader(
        train_dataset,
        batch_size=config["train_batch_size"],
        config=config,
        shuffle=True,
    )
    train_dataloader = next_dataloader(train_dataloader)

    test_dataloader = get_data_loader(
        test_dataset, batch_size=config["test_batch_size"], config=config, shuffle=False
    )

    load_end_time = datetime.now()
    print()
    print(f"Data loading ended at {load_end_time}")
    print(f"Elapsed time: {load_end_time - load_start_time}")

    optimizer = AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        weight_decay=config["weight_decay"],
    )
    lr_sched = get_cosine_schedule_with_warmup(
        optimizer, config["num_warmup_steps"], config["train_timesteps"]
    )
    step = 0

    ckpt_paths = sorted(glob(path.join(config["log_dir"], "ckpt-*.pt")))
    if len(ckpt_paths) > 0:
        ckpt_path = ckpt_paths[-1]
        ckpt = torch.load(ckpt_path, map_location=config["device"])
        model.load_state_dict(normalize_compiled_state_dict(ckpt["model"]))
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_sched.load_state_dict(ckpt["lr_sched"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print(f"Checkpoint loaded from {ckpt_path}")

    model = maybe_compile_model(model, config, True, default_modules=["transformer"])

    env_name = config["env"]
    train_env_args, test_env_args = SAMPLE_ENVIRONMENT[env_name](config)
    train_env_args = train_env_args[:10]
    test_env_args = test_env_args[:10]
    env_args = train_env_args + test_env_args

    if env_name == "darkroom":
        envs = DummyVecEnv([make_env(config, goal=arg) for arg in env_args])
    elif env_name == "dktd":
        envs = DummyVecEnv(
            [make_env(config, key=arg[:2], goal=arg[2:]) for arg in env_args]
        )
    else:
        raise NotImplementedError(f"Environment not supported: {env_name}")

    start_time = datetime.now()
    print(f"Training started at {start_time}")

    with tqdm(total=config["train_timesteps"], position=0, leave=True) as pbar:
        pbar.update(step)

        while True:
            batch = next(train_dataloader)

            step += 1

            with torch.autocast(
                device_type=config["device"].type,
                dtype=torch.bfloat16
                if config["mixed_precision"] == "bf16"
                else torch.float16,
                enabled=config["mixed_precision"] != "no",
            ):
                output = model(batch)

            loss = output["loss_action"]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 1
            )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= previous_scale:
                lr_sched.step()

            pbar.set_postfix(loss=loss.item())

            if step % config["summary_interval"] == 0:
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/loss_action", output["loss_action"], step)
                writer.add_scalar("train/lr", lr_sched.get_last_lr()[0], step)
                writer.add_scalar("train/acc_action", output["acc_action"].item(), step)

            # Eval
            if step % config["eval_interval"] == 0:
                torch.cuda.empty_cache()
                model.eval()
                eval_start_time = datetime.now()
                print(f"Evaluating started at {eval_start_time}")

                with torch.no_grad():
                    test_loss_action = 0.0
                    test_acc_action = 0.0
                    test_loss_reward = 0.0
                    test_acc_reward = 0.0
                    test_loss_next_state = 0.0
                    test_acc_next_state = 0.0
                    test_cnt = 0

                    for j, batch in enumerate(test_dataloader):
                        output = model(batch)
                        cnt = len(batch["states"])
                        test_loss_action += output["loss_action"].item() * cnt
                        test_acc_action += output["acc_action"].item() * cnt

                        if config["dynamics"]:
                            test_loss_reward += output["loss_reward"].item() * cnt
                            test_acc_reward += output["acc_reward"].item() * cnt
                            test_loss_next_state += (
                                output["loss_next_state"].item() * cnt
                            )
                            test_acc_next_state += output["acc_next_state"].item() * cnt

                        test_cnt += cnt

                writer.add_scalar("test/loss_action", test_loss_action / test_cnt, step)
                writer.add_scalar("test/acc_action", test_acc_action / test_cnt, step)

                eval_end_time = datetime.now()
                print()
                print(f"Evaluating ended at {eval_end_time}")
                print(f"Elapsed time: {eval_end_time - eval_start_time}")
                model.train()
                torch.cuda.empty_cache()

            pbar.update(1)

            # LOGGING
            if step % config["ckpt_interval"] == 0:
                # Remove old checkpoints
                ckpt_paths = sorted(glob(path.join(config["log_dir"], "ckpt-*.pt")))
                for ckpt_path in ckpt_paths:
                    os.remove(ckpt_path)

                new_ckpt_path = path.join(config["log_dir"], f"ckpt-{step}.pt")

                torch.save(
                    {
                        "step": step,
                        "config": config,
                        "model": checkpoint_state_dict(model),
                        "optimizer": optimizer.state_dict(),
                        "lr_sched": lr_sched.state_dict(),
                        "scaler": scaler.state_dict(),
                    },
                    new_ckpt_path,
                )
                print(f"\nCheckpoint saved to {new_ckpt_path}")

            if step >= config["train_timesteps"]:
                break

    writer.flush()

    envs.close()

    end_time = datetime.now()
    print()
    print(f"Training ended at {end_time}")
    print(f"Elapsed time: {end_time - start_time}")
