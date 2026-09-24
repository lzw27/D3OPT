"""Train a registered conditional diffusion model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from data.dataloader import MatrixDataset
from guided_diffusion.unet_1d import create_model_1d
from scripts.training_utils import (
    linear_alpha_bar,
    sample_training_indices,
    save_inference_checkpoint,
    training_loss,
)
from util.constraint_only_data import condition_bin_indices
from util.protocol import sha256, write_or_validate_protocol
from util.registry import TASKS


def load_task_tensors(task_name: str, data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    spec = TASKS[task_name]
    dataset = MatrixDataset(str(data_dir))
    values, conditions = zip(*(dataset[index] for index in range(len(dataset))))
    x = torch.from_numpy(np.stack(values)).float().reshape(
        len(values), *spec.sample_shape[1:]
    )
    y = torch.from_numpy(np.stack(conditions)).float().reshape(len(values), 1, 1)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("training tensors must be finite")
    return x, y


def load_checkpoint_model(task_name: str, path: Path, device: torch.device):
    spec = TASKS[task_name]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint[0] if isinstance(checkpoint, (list, tuple)) else checkpoint
    architecture = 'unet1d'
    model_kwargs = spec.model_kwargs
    metadata_path = path.with_suffix('.json')
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        training_protocol = metadata.get('training_protocol', {})
        architecture = training_protocol.get('model_architecture', 'unet1d')
        if architecture != 'unet1d':
            if training_protocol.get('task') != task_name:
                raise ValueError('checkpoint task does not match requested task')
            if metadata['training_summary']['checkpoint_sha256'] != sha256(path):
                raise ValueError('checkpoint hash does not match architecture metadata')
            model_kwargs = training_protocol['model_kwargs']
    model = create_training_model(task_name, architecture, model_kwargs)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def create_training_model(task_name, architecture, model_kwargs):
    if architecture == 'unet1d':
        return create_model_1d(**model_kwargs)
    if architecture == 'unet2d' and task_name == 'cced_vpe_10':
        from guided_diffusion.vector_unet2d import VectorUNet2D
        return VectorUNet2D(**model_kwargs)
    raise ValueError(f'unsupported model architecture {architecture} for {task_name}')


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(config: dict[str, Any]) -> dict[str, Any]:
    task_name = str(config["task"])
    spec = TASKS[task_name]
    data_dir = Path(config["data_dir"])
    output_dir = Path(config["output_dir"])
    checkpoint_path = Path(config["checkpoint_path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_path = data_dir / "matrix.mat"
    metadata_path = data_dir / "metadata.json"
    architecture = str(config.get('model_architecture', 'unet1d'))
    model_kwargs = config.get('model_kwargs', spec.model_kwargs)
    protocol = {
        "protocol_version": 1,
        "task": task_name,
        "data_generation_method": str(config["data_generation_method"]),
        "matrix": str(matrix_path),
        "matrix_sha256": sha256(matrix_path),
        "data_metadata": str(metadata_path),
        "data_metadata_sha256": sha256(metadata_path),
        "model_kwargs": model_kwargs,
        "sample_shape": list(spec.sample_shape),
        "seed": int(config["seed"]),
        "num_updates": int(config["num_updates"]),
        "batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "weight_decay": float(config["weight_decay"]),
        "gradient_clip": float(config["gradient_clip"]),
        "diffusion_steps": int(config["diffusion_steps"]),
        "beta_start": float(config["beta_start"]),
        "beta_end": float(config["beta_end"]),
        "sampling_strategy": str(config["sampling_strategy"]),
        "loss": "mean batch sum squared epsilon error",
    }
    if architecture != 'unet1d':
        protocol['model_architecture'] = architecture
        protocol['model_internal_shape'] = [1, 4, 4]
        protocol['grid_mapping'] = 'row_major_without_reordering_or_new_padding'
    digest = write_or_validate_protocol(output_dir, protocol)
    x_cpu, y_cpu = load_task_tensors(task_name, data_dir)
    sampling_strategy = str(config["sampling_strategy"])
    if sampling_strategy == "condition_balanced":
        bins = condition_bin_indices(
            y_cpu.numpy().reshape(-1),
            bounds=np.asarray(spec.condition_bounds),
        )
        pools = [
            torch.from_numpy(np.flatnonzero(bins == index)).long()
            for index in range(4)
        ]
    else:
        pools = None
    batch_size = int(config["batch_size"])
    if batch_size % 2:
        raise ValueError("training batch size must be even")
    seed = int(config["seed"])
    torch.manual_seed(seed)
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = create_training_model(task_name, architecture, model_kwargs).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    alpha_bar = linear_alpha_bar(
        int(config["diffusion_steps"]),
        float(config["beta_start"]),
        float(config["beta_end"]),
    )
    index_rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 2)
    state_path = output_dir / "training_state.pth"
    history_path = output_dir / "loss.jsonl"
    start = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["protocol_digest"] != digest:
            raise ValueError("training state uses a different protocol")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start = int(state["update"])
        index_rng.set_state(state["index_generator_state"])
        noise_rng.set_state(state["sample_generator_state"])
    updates = int(config["num_updates"])
    started = time.perf_counter()
    last_loss = float("nan")
    with history_path.open("a", encoding="utf-8") as history:
        for update in range(start + 1, updates + 1):
            indices = sample_training_indices(
                num_examples=len(x_cpu),
                batch_size=batch_size,
                strategy=sampling_strategy,
                generator=index_rng,
                condition_pools=pools,
            )
            x = x_cpu[indices].to(device)
            condition = y_cpu[indices].to(device)
            half = batch_size // 2
            first_t = torch.randint(
                0, len(alpha_bar), (half,), generator=noise_rng, device=device
            )
            timestep = torch.cat([first_t, len(alpha_bar) - first_t - 1])
            noise = torch.randn(x.shape, generator=noise_rng, device=device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, x, condition, timestep, noise, alpha_bar)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at update {update}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["gradient_clip"])
            )
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            if update == 1 or update % int(config["log_every"]) == 0 or update == updates:
                history.write(json.dumps({"update": update, "loss": last_loss, "gradient_norm": float(gradient_norm.detach().cpu())}, sort_keys=True) + "\n")
                history.flush()
            if update % int(config["save_every"]) == 0 or update == updates:
                _atomic_save({"protocol_digest": digest, "update": update, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "index_generator_state": index_rng.get_state(), "sample_generator_state": noise_rng.get_state()}, state_path)
    save_inference_checkpoint(model.eval(), checkpoint_path)
    summary = {"status": "complete", "protocol_digest": digest, "updates": updates, "last_loss": last_loss, "elapsed_seconds_this_process": time.perf_counter() - started, "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path), "parameter_count": sum(p.numel() for p in model.parameters())}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    checkpoint_path.with_suffix(".json").write_text(json.dumps({"training_protocol": protocol, "training_summary": summary}, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = train(yaml.safe_load(args.config.read_text()))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
