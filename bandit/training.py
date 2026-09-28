"""Single-device PyTorch trainer with resumable state and deterministic target sampling."""

import argparse
import json
import math
from pathlib import Path

import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .dataset import BanditDataset, assert_disjoint
from .model import make_model
from .optimizer_utils import configure_trainability, optimizer_groups
from .utils import SCHEMA, file_digest, load_config, project_path, write_json

ARCHITECTURE_KEYS = (
    "model",
    "num_arms",
    "context_steps",
    "tf_n_embd",
    "tf_n_head",
    "tf_n_layer",
    "tf_dim_feedforward",
    "n_compress_tokens",
    "compress_n_layers",
    "compress_n_heads",
    "short_memory_keep",
    "latent_update_mode",
    "always_use_latent_prefix",
)


def load_checkpoint(path, device="cpu"):
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("schema") != SCHEMA:
        raise ValueError("Incompatible checkpoint schema")
    model = make_model(payload["config"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    model, optimizer, scheduler, scaler, run_dir, step, config, data_digests, pretrain
):
    target = run_dir / f"checkpoint-{step:07d}"
    if target.exists():
        raise FileExistsError(f"Checkpoint already exists: {target}")
    staging = run_dir / f".checkpoint-{step:07d}.partial"
    staging.mkdir(parents=True, exist_ok=False)
    numpy_state = np.random.get_state()
    device = next(model.parameters()).device
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device)
            if device.type == "cuda"
            else None,
        },
        staging / "training-state.pt",
    )
    state = {
        "schema": SCHEMA,
        "config": config,
        "step": step,
        "phase": "pretrain" if pretrain else "distill",
        "data_digests": data_digests,
        "world_size": 1,
        "training_state_format": "pytorch-single-device-v1",
    }
    torch.save({**state, "model": model.state_dict()}, staging / "model.pt")
    write_json(staging / "training.json", state)
    staging.rename(target)
    write_json(run_dir / "latest.json", {"checkpoint": target.name, "step": step})


def restore_training_state(checkpoint, model, optimizer, scheduler, scaler):
    payload = torch.load(
        Path(checkpoint) / "model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(payload["model"], strict=True)
    state = torch.load(
        Path(checkpoint) / "training-state.pt", map_location="cpu", weights_only=True
    )
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    numpy_state = state["numpy_rng"]
    np.random.set_state(
        (numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch_rng"])
    device = next(model.parameters()).device
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)


def train(
    config,
    dataset_dir,
    run_dir,
    *,
    pretrain=False,
    resume=None,
    pretrained=None,
    stop_after=None,
    cpu=False,
):
    config = dict(config)
    dataset_dir, run_dir = Path(dataset_dir), Path(run_dir)
    if resume and pretrained:
        raise ValueError("Use either resume or pretrained, not both")
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    precision = config["mixed_precision"]
    if precision not in ("no", "fp16", "bf16"):
        raise ValueError("mixed_precision must be no, fp16, or bf16")
    amp_enabled = device.type == "cuda" and precision != "no"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and precision == "fp16")
    set_seed(config["seed"])
    steps = int(config["train_steps"])
    if (
        min(
            steps,
            config["batch_size"],
            config["gradient_accumulation_steps"],
            config["checkpoint_interval"],
            config["eval_interval"],
            config["log_interval"],
            config["validation_batches"],
        )
        < 1
    ):
        raise ValueError("Training step, batch, and interval settings must be positive")
    context = config["context_steps"] if pretrain or config["model"] == "AD" else None
    train_data = BanditDataset(dataset_dir / "train.hdf5", context, "train")
    validation_data = BanditDataset(
        dataset_dir / "validation.hdf5", context, "validation"
    )
    assert_disjoint(train_data, validation_data)
    if train_data.collection_config != validation_data.collection_config:
        raise ValueError(
            "Training and validation must use the same collection settings"
        )
    if config["num_arms"] != train_data.num_arms:
        raise ValueError("Model action space does not match the collection")
    # Preserve actual sampled delays/insertion points, including when the model
    # YAML's default environment differs from the collection supplied on the CLI.
    config["collection_config"] = train_data.collection_config
    data_digests = {
        split: file_digest(dataset_dir / f"{split}.hdf5")
        for split in ("train", "validation")
    }
    model = make_model(config).to(device)
    if pretrained:
        _, payload = load_checkpoint(pretrained)
        if payload["phase"] != "pretrain":
            raise ValueError(
                "--pretrained requires a compression-pretraining checkpoint"
            )
        if any(
            config.get(key) != payload["config"].get(key) for key in ARCHITECTURE_KEYS
        ):
            raise ValueError(
                "Pretrained architecture differs from training configuration"
            )
        model.load_state_dict(payload["model"], strict=True)
    configure_trainability(model, pretrain)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, config),
        betas=(config["beta1"], config["beta2"]),
        weight_decay=config["weight_decay"],
    )

    def learning_rate(step):
        warmup = min(int(config["warmup_steps"]), max(0, steps - 1))
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)
    start_step = 0
    if resume:
        metadata = json.loads(
            (Path(resume) / "training.json").read_text(encoding="utf-8")
        )
        if (
            metadata["schema"] != SCHEMA
            or metadata["config"] != config
            or metadata["data_digests"] != data_digests
        ):
            raise ValueError(
                "Resume requires identical configuration and collection files"
            )
        if metadata["phase"] != ("pretrain" if pretrain else "distill"):
            raise ValueError("Cannot resume across training phases")
        if metadata.get("training_state_format") != "pytorch-single-device-v1":
            raise ValueError(
                "Resume requires a native PyTorch training checkpoint; older model.pt files remain usable for evaluation and pretraining initialization"
            )
        restore_training_state(resume, model, optimizer, scheduler, scaler)
        start_step = metadata["step"]
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Run directory must be empty for fresh training: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    write_json(
        run_dir / "data.json",
        {"directory": dataset_dir.name, "digests": data_digests},
    )
    writer = SummaryWriter(str(run_dir / "tensorboard"))
    optimizer.zero_grad(set_to_none=True)
    end_step = min(steps, stop_after) if stop_after is not None else steps
    if end_step <= start_step:
        raise ValueError("Requested end step must exceed the resumed step")
    for update in range(start_step, end_step):
        model.train()
        total_loss = torch.zeros((), device=device)
        for micro in range(config["gradient_accumulation_steps"]):
            rng = np.random.default_rng(
                np.random.SeedSequence([config["seed"], update, micro, 0])
            )
            batch = train_data.sample_batch(config["batch_size"], rng, pretrain)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                output = model(batch, pretrain=pretrain)
                if not bool(torch.isfinite(output["loss"])):
                    raise FloatingPointError("Nonfinite training loss")

                total_loss += (
                    output["loss"].detach() / config["gradient_accumulation_steps"]
                )
            scaler.scale(
                output["loss"] / config["gradient_accumulation_steps"]
            ).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"]],
            config["max_grad_norm"],
        )
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        step = update + 1
        log = {"step": step}
        if step % config["log_interval"] == 0 or step == end_step:
            log["train_loss"] = float(total_loss)
            log["lr"] = scheduler.get_last_lr()[0]
        if step % config["eval_interval"] == 0 or step == end_step:
            model.eval()
            metrics = torch.zeros(2, device=device)
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ),
            ):
                for batch_index in range(config["validation_batches"]):
                    rng = np.random.default_rng(
                        np.random.SeedSequence([config["seed"], 991, batch_index])
                    )
                    batch = validation_data.sample_batch(
                        config["batch_size"], rng, pretrain
                    )
                    batch = {key: value.to(device) for key, value in batch.items()}
                    output = model(batch, pretrain=pretrain)
                    metrics += torch.stack((output["loss"], output["accuracy"]))
            metrics /= config["validation_batches"]
            log.update(
                validation_loss=float(metrics[0]), validation_accuracy=float(metrics[1])
            )
        if writer and len(log) > 1:
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log) + "\n")
            for key, value in log.items():
                if key != "step":
                    writer.add_scalar(key, value, step)
            print(json.dumps(log), flush=True)
        if step % config["checkpoint_interval"] == 0 or step == end_step:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                scaler,
                run_dir,
                step,
                config,
                data_digests,
                pretrain,
            )
    if writer:
        writer.close()
    return run_dir / f"checkpoint-{end_step:07d}"


def main(default_model="ad_short", pretrain=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_model)
    parser.add_argument("--env", default="delayed_adversarial_bandit")
    parser.add_argument("--dataset", default="datasets/delayed")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--pretrained")
    parser.add_argument(
        "--stop_after",
        type=int,
        help="Save early while retaining the planned LR schedule",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mixed_precision", choices=("no", "fp16", "bf16"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.resume:
        config = json.loads(
            (project_path(args.resume) / "training.json").read_text(encoding="utf-8")
        )["config"]
    else:
        config = load_config(args.config, args.env)
        if pretrain:
            config.update(config.get("pretrain", {}))
    for argument, key in (
        (args.steps, "train_steps"),
        (args.batch_size, "batch_size"),
        (args.seed, "seed"),
        (args.mixed_precision, "mixed_precision"),
    ):
        if argument is not None:
            config[key] = argument
    if pretrain and config["model"] != "RAD":
        raise ValueError("Pretraining requires a RAD config")
    target = train(
        config,
        project_path(args.dataset),
        project_path(args.run_dir),
        pretrain=pretrain,
        resume=project_path(args.resume) if args.resume else None,
        pretrained=project_path(args.pretrained) if args.pretrained else None,
        stop_after=args.stop_after,
        cpu=args.cpu,
    )
    print(f"Saved checkpoint: {target}")
