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
from training_utils import (
    add_training_arguments,
    apply_training_arguments,
    seed_data_worker,
    validate_checkpoint_config,
    model_config_path,
    write_run_metrics,
)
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


def pretrain_collate_fn(batch, grid_size):
    """Collate function for pre-training dataset (no query states/targets)."""
    import numpy as np
    import torch.nn.functional as F

    res = {}
    res["states"] = torch.tensor(
        np.array([item["states"] for item in batch]),
        requires_grad=False,
        dtype=torch.float,
    )
    res["actions"] = F.one_hot(
        torch.tensor(
            np.array([item["actions"] for item in batch]),
            requires_grad=False,
            dtype=torch.long,
        ),
        num_classes=5,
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
    from functools import partial

    collate_fn = partial(pretrain_collate_fn, grid_size=config["grid_size"])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=config["num_workers"],
        generator=None,
        worker_init_fn=seed_data_worker,
        persistent_workers=config["num_workers"] > 0,
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="RAD config name (without .yaml extension); defaults based on --env",
    )
    parser.add_argument(
        "--env", type=str, default="darkroom", help="Environment name: darkroom or dktd"
    )
    parser.add_argument(
        "--env_split_seed",
        type=int,
        default=None,
        help="Override env_split_seed from the config",
    )
    add_training_arguments(parser)
    args = parser.parse_args()
    env_config_map = {
        "darkroom": ("darkroom", "ppo_darkroom", "rad_dr"),
        "dktd": ("dktd", "ppo_dktd", "rad_dktd"),
    }
    if args.env not in env_config_map:
        raise ValueError(f"Unknown environment: {args.env}")
    env_cfg, alg_cfg, default_model_cfg = env_config_map[args.env]
    model_cfg = args.config or default_model_cfg
    config = get_config(f"./config/env/{env_cfg}.yaml")
    config.update(get_config(f"./config/algorithm/{alg_cfg}.yaml"))
    config.update(get_config(model_config_path(model_cfg)))
    config.update(config.pop("pretrain"))
    if args.env_split_seed is not None:
        config["env_split_seed"] = args.env_split_seed
    apply_training_arguments(config, args, pretrain=True)
    set_seed(config.get("seed", 42))
    runs_root = config.get("runs_root", "./runs")
    default_run_name = f"RAD-pretrain-{config['env']}-seed{config['env_split_seed']}"
    run_name = config.get("run_name", default_run_name)
    log_dir = path.join(runs_root, run_name)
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
    config.setdefault("traj_dir", "./datasets")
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
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir, flush_secs=15)
    print(f"Using Device: {config['device']}")
    with open(config_save_path, "w") as stream:
        yaml.dump(config, stream)
    model = MODEL[config["model"]](config).to(config["device"])
    load_start_time = datetime.now()
    print(f"Data loading started at {load_start_time}")
    train_dataset = CompressionPretrainDataset(
        config,
        config["traj_dir"],
        "train",
        config["train_n_stream"],
        config["train_source_timesteps"],
    )
    train_dataloader = get_pretrain_data_loader(
        train_dataset,
        batch_size=config["pretrain_batch_size"],
        config=config,
        shuffle=True,
    )
    load_end_time = datetime.now()
    print(f"Data loading ended at {load_end_time}")
    print(f"Elapsed time: {load_end_time - load_start_time}")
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
    ckpt_paths = sorted(glob(path.join(config["log_dir"], "pretrain-ckpt-*.pt")))
    if len(ckpt_paths) > 0:
        ckpt_path = ckpt_paths[-1]
        ckpt = torch.load(ckpt_path, map_location=config["device"], weights_only=False)
        validate_checkpoint_config(config, ckpt["config"], same_stage=True)
        load_result = model.load_state_dict(
            normalize_compiled_state_dict(ckpt["model"]),
            strict=bool(config.get("compressor_type")),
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
    train_dataloader = next_dataloader(train_dataloader)
    start_time = datetime.now()
    print(f"Pre-training started at {start_time}")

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
                output = model(batch, pretrain=True)
            optimizer.zero_grad()
            scaler.scale(output["loss_total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 1.0
            )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            loss = output["loss_total"]
            if scaler.get_scale() >= previous_scale:
                lr_sched.step()
            pbar.set_postfix(
                loss_total=loss.item(), loss_recon=output["loss_recon"].item()
            )
            if (
                step % config["summary_interval"] == 0
                or step == config["pretrain_timesteps"]
            ):
                for key, value in output.items():
                    writer.add_scalar(
                        f"pretrain/{key}", value.detach().float().item(), step
                    )
                writer.add_scalar("pretrain/lr", lr_sched.get_last_lr()[0], step)
            if step % config["ckpt_interval"] == 0:
                ckpt_paths = sorted(
                    glob(path.join(config["log_dir"], "pretrain-ckpt-*.pt"))
                )
                for old_ckpt_path in ckpt_paths:
                    os.remove(old_ckpt_path)
                new_ckpt_path = path.join(config["log_dir"], f"pretrain-ckpt-{step}.pt")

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
            pbar.update(1)
    final_path = path.join(config["log_dir"], "pretrain-final.pt")

    torch.save(
        {
            "step": step,
            "config": config,
            "model": checkpoint_state_dict(model),
        },
        final_path,
    )
    print(f"\nFinal model saved to {final_path}")
    if "output" in locals():
        write_run_metrics(
            model,
            config,
            output,
            (datetime.now() - start_time).total_seconds(),
            pretrain=True,
        )
    writer.flush()
    end_time = datetime.now()
    print(f"\nPre-training ended at {end_time}")
    print(f"Elapsed time: {end_time - start_time}")
