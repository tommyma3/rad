"""
Pre-training script for Compression Transformer.

This script trains the compression transformer using reconstruction loss
before fine-tuning the full RAD system.

Usage:
    python train_pretrain_compression.py

Pass --cpu to train on CPU.
"""

from datetime import datetime
import os
import os.path as path
from glob import glob
import argparse

from utils import set_seed

import yaml
import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter

from dataset import CompressionPretrainDataset
from model import MODEL
from utils import (
    checkpoint_state_dict,
    configure_torch_runtime,
    get_config,
    get_data_loader,
    maybe_compile_model,
    next_dataloader,
    normalize_compiled_state_dict,
)
from transformers import get_cosine_schedule_with_warmup

import multiprocessing
from tqdm import tqdm

CHECKPOINT_FORMAT = "metaworld-sar-v1"


def apply_overrides(config, override):
    for option in override.split("|"):
        if not option:
            continue
        address, value = option.split("=", 1)
        keys = address.split(".")
        here = config
        for key in keys[:-1]:
            if key not in here:
                here[key] = {}
            here = here[key]
        if keys[-1] not in here:
            print(f"Warning: {address} is not defined in config file.")
        here[keys[-1]] = yaml.load(value, Loader=yaml.FullLoader)


def pretrain_collate_fn(batch):
    """Collate function for pre-training dataset (no query states/targets)."""
    import numpy as np

    res = {}
    res["states"] = torch.tensor(
        np.array([item["states"] for item in batch]),
        requires_grad=False,
        dtype=torch.float,
    )
    res["actions"] = torch.tensor(
        np.array([item["actions"] for item in batch]),
        requires_grad=False,
        dtype=torch.float,
    )
    res["rewards"] = torch.tensor(
        np.array([item["rewards"] for item in batch]),
        dtype=torch.float,
        requires_grad=False,
    )
    res["next_states"] = torch.tensor(
        np.array([item["next_states"] for item in batch]),
        requires_grad=False,
        dtype=torch.float,
    )

    return res


def get_pretrain_data_loader(dataset, batch_size, config, shuffle=True):
    """Data loader for pre-training with custom collate function."""
    from torch.utils.data import DataLoader

    collate_fn = pretrain_collate_fn
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=config["num_workers"],
        persistent_workers=config["num_workers"] > 0,
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="rad_ml1",
        help="RAD config name (without .yaml extension)",
    )
    parser.add_argument(
        "--override",
        "-o",
        default="",
        help='Override config entries, e.g. "task=push-v3|train_source_timesteps=10000"',
    )
    parser.add_argument("--cpu", action="store_true", help="Train on CPU")
    args = parser.parse_args()

    config = get_config("./config/env/ml1.yaml")
    config.update(get_config("./config/algorithm/ppo_ml1.yaml"))
    config.update(get_config(f"./config/model/{args.config}.yaml"))
    config.update(config.pop("pretrain"))
    apply_overrides(config, args.override)

    # Set seed for reproducibility
    set_seed(config.get("seed", 42))

    runs_root = config.get("runs_root", "./runs")
    default_run_name = f"RAD-pretrain-ml1-{config['task']}"
    run_name = config.get("run_name", default_run_name)
    log_dir = path.join(runs_root, run_name)

    # Check if already exists
    config_save_path = path.join(log_dir, "config.yaml")
    try:
        with open(config_save_path, "r") as f:
            f.read(1)
            config_exists = True
    except FileNotFoundError:
        config_exists = False

    if config_exists:
        print(f"WARNING: {log_dir} already exists. Skipping...")
        exit(0)

    config["log_dir"] = log_dir
    config["traj_dir"] = "./datasets"
    config["mixed_precision"] = config.get("mixed_precision", "bf16")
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

    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir, flush_secs=15)
    print(f"Using Device: {config['device']}")

    # Create model
    model = MODEL[config["model"]](config).to(config["device"])

    load_start_time = datetime.now()
    print(f"Data loading started at {load_start_time}")

    # Create pre-training dataset
    train_dataset = CompressionPretrainDataset(
        config,
        config["traj_dir"],
        "train",
        config["train_n_stream"],
        config["train_source_timesteps"],
        n_seed=config.get("train_n_seed"),
    )

    train_dataloader = get_pretrain_data_loader(
        train_dataset,
        batch_size=config["pretrain_batch_size"],
        config=config,
        shuffle=True,
    )
    train_dataloader = next_dataloader(train_dataloader)

    load_end_time = datetime.now()
    print(f"Data loading ended at {load_end_time}")
    print(f"Elapsed time: {load_end_time - load_start_time}")

    # Optimizer - only for compression-related parameters
    compression_params = (
        list(model.compression_transformer.parameters())
        + list(model.reconstruction_decoder.parameters())
        + list(model.embed_state.parameters())
        + list(model.embed_action.parameters())
        + list(model.embed_reward.parameters())
        + [model.type_embedding]
    )

    optimizer = AdamW(
        compression_params,
        lr=config["pretrain_lr"],
        betas=(config["beta1"], config["beta2"]),
        weight_decay=config["weight_decay"],
    )

    lr_sched = get_cosine_schedule_with_warmup(
        optimizer, config["pretrain_warmup_steps"], config["pretrain_timesteps"]
    )

    step = 0

    # Load checkpoint if exists
    ckpt_paths = sorted(glob(path.join(config["log_dir"], "pretrain-ckpt-*.pt")))
    if len(ckpt_paths) > 0:
        ckpt_path = ckpt_paths[-1]
        ckpt = torch.load(ckpt_path, map_location=config["device"])
        if ckpt.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"{ckpt_path} uses the legacy packed-transition checkpoint format; "
                "start a new pretraining run"
            )
        load_result = model.load_state_dict(
            normalize_compiled_state_dict(ckpt["model"]), strict=False
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_sched.load_state_dict(ckpt["lr_sched"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print(f"Checkpoint loaded from {ckpt_path}")
        if load_result.missing_keys:
            print(
                f"Missing model keys initialized from current config: {load_result.missing_keys}"
            )
        if load_result.unexpected_keys:
            print(f"Unexpected model keys ignored: {load_result.unexpected_keys}")

    model = maybe_compile_model(
        model,
        config,
        True,
        default_modules=["compression_transformer", "reconstruction_decoder"],
    )

    start_time = datetime.now()
    print(f"Pre-training started at {start_time}")

    # Training loop
    with tqdm(total=config["pretrain_timesteps"], position=0, leave=True) as pbar:
        pbar.update(step)

        while step < config["pretrain_timesteps"]:
            batch = next(train_dataloader)

            step += 1

            with torch.autocast(
                device_type=config["device"].type,
                dtype=torch.bfloat16
                if config["mixed_precision"] == "bf16"
                else torch.float16,
                enabled=config["mixed_precision"] != "no",
            ):
                output = model.forward_pretrain_compression(batch)

            loss = output["loss_recon"]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 1.0
            )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= previous_scale:
                lr_sched.step()

            pbar.set_postfix(loss_recon=loss.item())

            # Logging
            if step % config["summary_interval"] == 0:
                writer.add_scalar("pretrain/loss_recon", loss.item(), step)
                writer.add_scalar("pretrain/lr", lr_sched.get_last_lr()[0], step)

            # Save checkpoint
            if step % config["ckpt_interval"] == 0:
                # Remove old checkpoints
                ckpt_paths = sorted(
                    glob(path.join(config["log_dir"], "pretrain-ckpt-*.pt"))
                )
                for old_ckpt_path in ckpt_paths:
                    os.remove(old_ckpt_path)

                new_ckpt_path = path.join(config["log_dir"], f"pretrain-ckpt-{step}.pt")

                torch.save(
                    {
                        "format": CHECKPOINT_FORMAT,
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

            pbar.update(1)

    # Save final model
    final_path = path.join(config["log_dir"], "pretrain-final.pt")

    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "step": step,
            "config": config,
            "model": checkpoint_state_dict(model),
        },
        final_path,
    )
    print(f"\nFinal model saved to {final_path}")

    writer.flush()

    end_time = datetime.now()
    print(f"\nPre-training ended at {end_time}")
    print(f"Elapsed time: {end_time - start_time}")
