"""Configuration and checkpoint helpers for core RAD training."""

from pathlib import Path
import json
import random


def model_config_path(name):
    return (
        name
        if Path(name).suffix in (".yaml", ".yml")
        else f"./config/model/{name}.yaml"
    )


def write_run_metrics(model, config, output, elapsed_seconds, pretrain=False):
    import torch

    metrics = {
        key: value.detach().float().item() if torch.is_tensor(value) else value
        for key, value in output.items()
    }
    metrics.update(
        elapsed_seconds=elapsed_seconds,
        parameter_count=sum(p.numel() for p in model.parameters()),
        compressor_parameter_count=sum(
            p.numel() for p in model.compression_transformer.parameters()
        ),
        amp_retries=config.get("amp_retries", 0),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(config["device"])
        if config["device"].type == "cuda"
        else 0,
    )
    stage = "pretrain" if pretrain else "train"
    (Path(config["log_dir"]) / f"{stage}-metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )


def seed_data_worker(worker_id):
    import torch

    info = torch.utils.data.get_worker_info()
    if hasattr(info.dataset, "rng"):
        info.dataset.rng = random.Random(info.seed)


def add_training_arguments(parser):
    parser.add_argument("--seed", type=int)
    parser.add_argument("--runs_root")
    parser.add_argument("--run_name")
    parser.add_argument("--traj_dir")
    parser.add_argument("--steps", type=int, help="Optimizer update budget")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--cpu", action="store_true")


def apply_training_arguments(config, args, pretrain=False):
    for key in ("seed", "runs_root", "run_name", "traj_dir", "num_workers"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    for arg, key in [
        ("steps", "pretrain_timesteps" if pretrain else "train_timesteps"),
        ("batch_size", "pretrain_batch_size" if pretrain else "train_batch_size"),
    ]:
        value = getattr(args, arg)
        if value is not None:
            if value < 1:
                raise ValueError(f"--{arg} must be positive")
            config[key] = value
    if args.no_compile or args.cpu:
        config["torch_compile"] = False
    if args.cpu:
        config["mixed_precision"] = "no"


def validate_checkpoint_config(expected, actual, same_stage=False):
    keys = ["tf_n_embd", "compress_n_layers", "compress_n_heads", "n_compress_tokens"]
    if (
        expected.get("compressor_type", "ae") != "ae"
        or actual.get("compressor_type", "ae") != "ae"
    ):
        raise ValueError("This release supports the standard RAD autoencoder only")
    if same_stage:
        keys += [
            "n_transit",
            "always_use_latent_prefix",
            "latent_update_mode",
            "first_recent_capacity",
            "recurrent_recent_capacity",
        ]
    for key in keys:
        if expected.get(key) != actual.get(key):
            raise ValueError(
                f"Checkpoint mismatch for {key}: expected {expected.get(key)!r}, got {actual.get(key)!r}"
            )
