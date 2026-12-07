from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.data import (
    DATASET_NAMES, MsaDataset, compute_feature_stats, infer_dataset_name, load_processed_data,
    make_crossfit_split, save_feature_stats,
)
from cflaua.experts import VARIANCE_CALIBRATION_FILE, AVExpert, AVExpertConfig, load_expert
from cflaua.training import evaluate_expert, fit_variance_calibration, train_expert
from cflaua.utils import indices_digest, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an A/V-only Gaussian NLL expert.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_name", choices=DATASET_NAMES, default="auto")
    parser.add_argument("--modal", choices=["a", "v", "av"], default="av")
    parser.add_argument("--pooling", choices=["mean", "attn"], default="attn")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lambda_point", type=float, default=1.0)
    parser.add_argument("--lambda_nll", type=float, default=0.2)
    parser.add_argument("--num_train_epochs", type=int, default=20)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold_id", type=int, default=None)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--fold_seed", type=int, default=2026)
    parser.add_argument("--inner_valid_ratio", type=float, default=0.1)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "args.json", vars(args))
    data = load_processed_data(args.data_path)
    dataset_name = infer_dataset_name(args.data_path, data.get("metadata"), args.dataset_name)
    num_train = len(data["train"]["regression_labels"])
    if args.max_train_samples is not None:
        num_train = min(num_train, args.max_train_samples)
    base_indices = np.arange(num_train)
    if args.fold_id is None:
        train_indices = base_indices
        valid_indices = np.arange(len(data["valid"]["regression_labels"]))[: args.max_eval_samples]
        valid_payload = data["valid"]
        holdout_indices = None
        mode = "final"
    else:
        split = make_crossfit_split(num_train, args.fold_id, args.num_folds, args.fold_seed, args.inner_valid_ratio)
        train_indices, valid_indices, holdout_indices = split.train_indices, split.inner_valid_indices, split.holdout_indices
        valid_payload = data["train"]
        mode = "crossfit"
        torch.save(
            {
                "train_indices": torch.tensor(train_indices),
                "inner_valid_indices": torch.tensor(valid_indices),
                "holdout_indices": torch.tensor(holdout_indices),
            },
            output / "split_indices.pt",
        )
    stats = compute_feature_stats(data["train"], train_indices)
    save_feature_stats(output, stats)
    train_set = MsaDataset(data["train"], train_indices, stats, lazy_av=True)
    valid_set = MsaDataset(valid_payload, valid_indices, stats, lazy_av=True)
    train_loader = DataLoader(train_set, args.train_batch_size, shuffle=True, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_set, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    config = AVExpertConfig(
        audio_dim=int(np.asarray(data["train"]["audio"]).shape[-1]),
        vision_dim=int(np.asarray(data["train"]["vision"]).shape[-1]),
        hidden_dim=args.hidden_dim, num_layers=args.num_layers, num_heads=args.num_heads,
        dropout=args.dropout, modal=args.modal, pooling=args.pooling,
        lambda_point=args.lambda_point, lambda_nll=args.lambda_nll,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AVExpert(config).to(device)
    metadata = {
        "data_path": args.data_path,
        "dataset_name": dataset_name,
        "seed": args.seed,
        "training_mode": mode,
        "fold_id": args.fold_id,
        "num_folds": args.num_folds if args.fold_id is not None else None,
        "train_indices_digest": indices_digest(train_indices),
        "selection_indices_digest": indices_digest(valid_indices),
    }
    train_expert(
        model, train_loader, valid_loader, output, dataset_name, metadata, args.num_train_epochs,
        args.learning_rate, args.weight_decay, args.warmup_ratio, args.gradient_accumulation_steps,
        args.early_stopping_patience, device,
    )
    best = load_expert(output, device).to(device)
    variance_shift = fit_variance_calibration(best, valid_loader, device)
    save_json(output / VARIANCE_CALIBRATION_FILE, {"log_var_shift": variance_shift})
    best = load_expert(output, device).to(device)
    if holdout_indices is not None:
        eval_set = MsaDataset(data["train"], holdout_indices, stats, lazy_av=True)
        filename = "metrics_oof_holdout.json"
    else:
        test_indices = np.arange(len(data["test"]["regression_labels"]))[: args.max_eval_samples]
        eval_set = MsaDataset(data["test"], test_indices, stats, lazy_av=True)
        filename = "metrics_test.json"
    metrics = evaluate_expert(best, DataLoader(eval_set, args.eval_batch_size, shuffle=False, num_workers=args.num_workers), device, dataset_name)
    save_json(output / filename, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
