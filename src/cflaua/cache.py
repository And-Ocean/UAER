from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from cflaua.data import MsaDataset, load_feature_stats
from cflaua.experts import load_expert
from cflaua.utils import load_json, move_to_device, save_json


def discover_seed_checkpoints(root: str | Path) -> list[Path]:
    checkpoints = sorted(path for path in Path(root).glob("seed_*") if (path / "model.pt").exists())
    if len(checkpoints) < 2:
        raise ValueError(f"At least two seed checkpoints are required under {root}")
    return checkpoints


@torch.no_grad()
def predict_checkpoints(
    checkpoints: list[Path],
    payload: dict,
    indices,
    expert_type: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    all_mu, all_log_var = [], []
    labels = None
    source_indices = None
    for checkpoint in checkpoints:
        stats = load_feature_stats(checkpoint) if expert_type == "av" else None
        dataset = MsaDataset(
            payload,
            indices=indices,
            feature_stats=stats,
            text_only=expert_type == "text",
            lazy_av=expert_type == "av",
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        model = load_expert(checkpoint, device).to(device).eval()
        mu_parts, log_var_parts, label_parts, index_parts = [], [], [], []
        for batch in tqdm(loader, desc=f"cache {expert_type}:{checkpoint.name}", leave=False):
            batch = move_to_device(batch, device)
            output = model(**batch)
            mu_parts.append(output["mu"].detach().float().cpu())
            log_var_parts.append(output["log_var"].detach().float().cpu())
            label_parts.append(batch["labels"].detach().float().cpu())
            index_parts.append(batch["index"].detach().cpu())
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        current_labels = torch.cat(label_parts)
        current_indices = torch.cat(index_parts)
        if labels is not None and (not torch.equal(labels, current_labels) or not torch.equal(source_indices, current_indices)):
            raise ValueError(f"Checkpoint predictions are misaligned under {checkpoint}")
        labels, source_indices = current_labels, current_indices
        all_mu.append(torch.cat(mu_parts))
        all_log_var.append(torch.cat(log_var_parts))
    return {
        "mu_samples": torch.stack(all_mu),
        "log_var_samples": torch.stack(all_log_var),
        "labels": labels,
        "indices": source_indices,
    }


def summarize_expert(samples: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    mu = samples["mu_samples"]
    log_var = samples["log_var_samples"]
    return {
        f"{prefix}_mu_samples": mu,
        f"{prefix}_log_var_samples": log_var,
        f"y_{prefix}": mu.mean(0),
        f"aleatoric_var_{prefix}": torch.exp(log_var).mean(0),
        f"epistemic_var_{prefix}": mu.var(0, unbiased=False),
    }


def collect_final_ensemble(
    root: str | Path,
    payload: dict,
    expert_type: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return predict_checkpoints(
        discover_seed_checkpoints(root), payload, None, expert_type, batch_size, num_workers, device
    )


def collect_oof_ensemble(
    root: str | Path,
    payload: dict,
    num_folds: int,
    expert_type: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    num_samples = len(payload["regression_labels"])
    output_mu = output_log_var = None
    covered = torch.zeros(num_samples, dtype=torch.bool)
    for fold_id in range(num_folds):
        fold_root = Path(root) / f"fold_{fold_id}"
        checkpoints = discover_seed_checkpoints(fold_root)
        split_state = torch.load(checkpoints[0] / "split_indices.pt", map_location="cpu")
        holdout = split_state["holdout_indices"].long()
        for checkpoint in checkpoints[1:]:
            other = torch.load(checkpoint / "split_indices.pt", map_location="cpu")["holdout_indices"].long()
            if not torch.equal(holdout, other):
                raise ValueError(f"Seed holdout mismatch in {fold_root}")
        prediction = predict_checkpoints(
            checkpoints, payload, holdout.numpy(), expert_type, batch_size, num_workers, device
        )
        if output_mu is None:
            seeds = prediction["mu_samples"].shape[0]
            output_mu = torch.empty((seeds, num_samples), dtype=torch.float32)
            output_log_var = torch.empty((seeds, num_samples), dtype=torch.float32)
        if prediction["mu_samples"].shape[0] != output_mu.shape[0]:
            raise ValueError("Every OOF fold must contain the same number of expert seeds")
        if covered[holdout].any():
            raise ValueError(f"OOF folds overlap at fold={fold_id}")
        output_mu[:, holdout] = prediction["mu_samples"]
        output_log_var[:, holdout] = prediction["log_var_samples"]
        covered[holdout] = True
    if not covered.all():
        missing = torch.where(~covered)[0].tolist()
        raise ValueError(f"OOF predictions do not cover train samples: {missing[:10]}")
    return {
        "mu_samples": output_mu,
        "log_var_samples": output_log_var,
        "labels": torch.tensor(payload["regression_labels"], dtype=torch.float32),
        "indices": torch.arange(num_samples),
    }


def build_arbitration_cache(
    data: dict,
    text_oof_root: str | Path,
    av_oof_root: str | Path,
    text_final_root: str | Path,
    av_final_root: str | Path,
    output_dir: str | Path,
    num_folds: int,
    batch_size: int = 64,
    num_workers: int = 2,
    device: torch.device | None = None,
    train_cache_mode: str = "oof",
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if train_cache_mode not in {"oof", "in_sample"}:
        raise ValueError(f"Unsupported train_cache_mode={train_cache_mode!r}")

    for split in ("train", "valid", "test"):
        if split == "train" and train_cache_mode == "oof":
            text = collect_oof_ensemble(
                text_oof_root, data[split], num_folds, "text", batch_size, num_workers, device
            )
            av = collect_oof_ensemble(
                av_oof_root, data[split], num_folds, "av", batch_size, num_workers, device
            )
        else:
            text = collect_final_ensemble(
                text_final_root, data[split], "text", batch_size, num_workers, device
            )
            av = collect_final_ensemble(
                av_final_root, data[split], "av", batch_size, num_workers, device
            )
        if not torch.equal(text["indices"], av["indices"]) or not torch.allclose(text["labels"], av["labels"]):
            raise ValueError(f"Text/A-V cache mismatch for split={split}")
        payload = {
            "labels": text["labels"],
            "indices": text["indices"],
            **summarize_expert(text, "text"),
            **summarize_expert(av, "av"),
        }
        payload["total_var_text"] = payload["aleatoric_var_text"] + payload["epistemic_var_text"]
        payload["total_var_av"] = payload["aleatoric_var_av"] + payload["epistemic_var_av"]
        torch.save(payload, output / f"{split}.pt")
        del text, av, payload
    save_json(
        output / "metadata.json",
        {
            "cache_type": f"{train_cache_mode}_arbitration",
            "train_cache_mode": train_cache_mode,
            "num_folds": num_folds,
            "text_oof_root": str(text_oof_root),
            "av_oof_root": str(av_oof_root),
            "text_final_root": str(text_final_root),
            "av_final_root": str(av_final_root),
        },
    )
    return output
