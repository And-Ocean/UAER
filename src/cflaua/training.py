from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_scheduler

from cflaua.metrics import compute_regression_metrics
from cflaua.utils import move_to_device, save_json


@torch.no_grad()
def fit_variance_calibration(model, loader: DataLoader, device: torch.device) -> float:
    """Fit the NLL-optimal additive log-variance shift on held-out data."""
    model.eval()
    weighted_residuals = []
    original_shift = float(getattr(model, "log_var_shift", 0.0))
    model.log_var_shift = 0.0
    for batch in loader:
        batch = move_to_device(batch, device)
        output = model(**batch)
        residual_sq = (batch["labels"].float() - output["mu"].float()).square()
        weighted_residuals.append(residual_sq * torch.exp(-output["log_var"].float()))
    model.log_var_shift = original_shift
    ratio = torch.cat(weighted_residuals).mean().clamp(min=1e-6)
    return float(ratio.log().clamp(-6.0, 6.0).cpu())


@torch.no_grad()
def evaluate_expert(model, loader: DataLoader, device: torch.device, dataset_name: str) -> dict[str, float]:
    model.eval()
    predictions, labels, losses = [], [], []
    for batch in loader:
        batch = move_to_device(batch, device)
        output = model(**batch)
        predictions.extend(output["mu"].detach().cpu().tolist())
        labels.extend(batch["labels"].detach().cpu().tolist())
        losses.append(float(output.get("nll", output["loss"]).detach().cpu()))
    metrics = compute_regression_metrics(predictions, labels, dataset_name)
    metrics["NLL"] = round(float(np.mean(losses)), 6)
    return metrics


def train_expert(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    output_dir: str | Path,
    dataset_name: str,
    metadata: dict,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    gradient_accumulation_steps: int,
    patience: int,
    device: torch.device,
) -> dict[str, float]:
    from cflaua.experts import save_expert

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / gradient_accumulation_steps)
    total_steps = max(1, updates_per_epoch * num_epochs)
    scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps
    )
    best_mae, stale, best_metrics = float("inf"), 0, {}
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        progress = tqdm(train_loader, desc=f"expert epoch {epoch}/{num_epochs}")
        for step, batch in enumerate(progress, start=1):
            batch = move_to_device(batch, device)
            result = model(**batch)
            (result["loss"] / gradient_accumulation_steps).backward()
            if step % gradient_accumulation_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress.set_postfix(loss=f"{float(result['loss'].detach()):.4f}")
        metrics = evaluate_expert(model, valid_loader, device, dataset_name)
        metrics["epoch"] = epoch
        save_json(output / "metrics_valid_latest.json", metrics)
        if metrics["MAE"] < best_mae:
            best_mae, stale, best_metrics = metrics["MAE"], 0, metrics
            save_expert(model, output, {**metadata, "best_valid_metrics": metrics})
        else:
            stale += 1
            if stale >= patience:
                break
    return best_metrics
