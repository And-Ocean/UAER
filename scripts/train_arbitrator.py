from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.arbitration import (
    FEATURE_ABLATIONS, FeatureScaler, PreferenceRouter, build_features,
    feature_names_for_ablation, loss_aware_action, pairwise_utility_votes, point_loss,
    transform_utility_votes, uncertainty_routing_loss, convex_task_loss,
)
from cflaua.metrics import compute_regression_metrics
from cflaua.utils import save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the UAER relative-utility preference router.")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_name", choices=["MOSI", "MOSEI", "SIMS", "SIMSV2"], required=True)
    parser.add_argument("--utility_loss", choices=["mae", "mse", "huber"], default="mae")
    parser.add_argument("--decision_loss", choices=["mae", "mse", "huber"], default="mae")
    parser.add_argument("--task_loss_type", choices=["mse", "mae", "huber"], default="mse",
                        help="Training loss on the convex action; independent of inference decision_loss.")
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument("--tie_epsilon", type=float, default=1e-4)
    parser.add_argument(
        "--vote_mode", choices=["matched", "cartesian", "effective_cartesian"], default="matched"
    )
    parser.add_argument(
        "--utility_target_mode",
        choices=["soft", "shuffled", "hard", "margin"],
        default="soft",
        help="Transform relative-utility BCE targets while keeping experts and inputs fixed.",
    )
    parser.add_argument(
        "--utility_target_seed",
        type=int,
        default=2026,
        help="Fixed permutation seed for shuffled utility targets.",
    )
    parser.add_argument(
        "--feature_ablation",
        choices=[*FEATURE_ABLATIONS.keys(), "shuffled_uncertainty"],
        default="full",
    )
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--early_stopping_patience", type=int, default=12)
    parser.add_argument("--lambda_decision", type=float, default=0.0)
    parser.add_argument("--lambda_preference", type=float, default=1.0)
    parser.add_argument(
        "--lambda_uncertainty",
        type=float,
        default=0.0,
        help="Weight of the EUAR-style aleatoric uncertainty routing loss.",
    )
    parser.add_argument("--calibrate_action_scale", action="store_true")
    parser.add_argument("--calibrate_preference_weight", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_split(cache_dir: Path, split: str) -> dict[str, torch.Tensor]:
    return torch.load(cache_dir / f"{split}.pt", map_location="cpu")


def shuffle_uncertainty_columns(features: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Destroy sample-wise variance information without changing its marginal distribution."""
    shuffled = features.clone()
    for column in (2, 3, 4, 5):
        shuffled[:, column] = shuffled[torch.randperm(len(shuffled), generator=generator), column]
    return shuffled


@torch.no_grad()
def posterior_outputs(model, features: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    model.eval()
    return {key: value.cpu() for key, value in model(features.to(device)).items()}


def preference_metrics(cache, router, wins, trials, utility_loss, huber_delta) -> dict[str, float]:
    text_loss = point_loss(cache["y_text"], cache["labels"], utility_loss, huber_delta)
    av_loss = point_loss(cache["y_av"], cache["labels"], utility_loss, huber_delta)
    target = (av_loss < text_loss).numpy().astype(np.int64)
    score = router["p_av"].numpy()
    selector = score >= 0.5
    prevalence = float(target.mean())
    selected_prediction = np.where(selector, cache["y_av"].numpy(), cache["y_text"].numpy())
    selected_error = np.abs(selected_prediction - cache["labels"].numpy())
    oracle_error = np.minimum(
        np.abs(cache["y_text"].numpy() - cache["labels"].numpy()),
        np.abs(cache["y_av"].numpy() - cache["labels"].numpy()),
    )
    result = {
        "preference_brier": round(float(brier_score_loss(target, score)), 6),
        "preference_prior_brier": round(float(brier_score_loss(target, np.full_like(score, prevalence))), 6),
        "preference_auprc": round(float(average_precision_score(target, score)), 6),
        "selector_accuracy": round(float(np.mean(selector == target)), 6),
        "routing_regret": round(float(np.mean(selected_error - oracle_error)), 6),
        "av_better_rate": round(prevalence, 6),
    }
    result["preference_auroc"] = round(float(roc_auc_score(target, score)), 6) if len(np.unique(target)) > 1 else 0.5
    correct = (selector == target).astype(np.float64)
    selector_error = 1.0 - correct
    margin_confidence = 2.0 * np.abs(score - 0.5)
    margin_uncertainty = 1.0 - margin_confidence
    result["preference_margin_correctness_corr"] = (
        round(float(np.corrcoef(margin_confidence, correct)[0, 1]), 6)
        if np.std(correct) > 0 and np.std(margin_confidence) > 0 else 0.0
    )
    result["preference_margin_selector_error_auroc"] = (
        round(float(roc_auc_score(selector_error, margin_uncertainty)), 6)
        if len(np.unique(selector_error)) > 1 else 0.5
    )
    return result


def fixed_alpha_search(
    valid, action_type: str, selection_loss: str, huber_delta: float
) -> tuple[float, float]:
    best_alpha, best_loss = 0.0, float("inf")
    for alpha in torch.linspace(0, 1, 101):
        prediction = loss_aware_action(valid, torch.full_like(valid["labels"], alpha), action_type, huber_delta)
        loss = float(point_loss(prediction, valid["labels"], selection_loss, huber_delta).mean())
        if loss < best_loss:
            best_alpha, best_loss = float(alpha), loss
    return best_alpha, best_loss


def evaluate_predictions(cache, prediction, dataset_name: str) -> dict[str, float]:
    return compute_regression_metrics(prediction.numpy(), cache["labels"].numpy(), dataset_name)


def fit_action_scale(prediction, labels, loss_type: str, huber_delta: float) -> tuple[float, float]:
    """Fit a positive, zero-preserving decision scale on validation data."""
    scales = torch.linspace(0.5, 1.5, 1001, dtype=prediction.dtype)
    losses = point_loss(scales[:, None] * prediction[None, :], labels[None, :], loss_type, huber_delta).mean(1)
    best = int(losses.argmin())
    return float(scales[best]), float(losses[best])


def fit_preference_weight_calibration(
    p_av: torch.Tensor,
    y_text: torch.Tensor,
    y_av: torch.Tensor,
    labels: torch.Tensor,
    loss_type: str,
    huber_delta: float,
) -> tuple[float, float, float]:
    """Fit a monotone logit map from preference probability to action weight."""
    logit = torch.logit(p_av.clamp(1e-5, 1 - 1e-5))
    raw_slope = torch.tensor(0.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.Adam([raw_slope, bias], lr=0.05)
    best = (float("inf"), 1.0, 0.0)
    for _ in range(500):
        slope = torch.nn.functional.softplus(raw_slope)
        weight = torch.sigmoid(slope * logit + bias)
        prediction = (1.0 - weight) * y_text + weight * y_av
        loss = point_loss(prediction, labels, loss_type, huber_delta).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        if value < best[0]:
            best = (value, float(slope.detach()), float(bias.detach()))
    return best[1], best[2], best[0]


def calibrate_preference_weight(p_av: torch.Tensor, slope: float, bias: float) -> torch.Tensor:
    return torch.sigmoid(slope * torch.logit(p_av.clamp(1e-5, 1 - 1e-5)) + bias)


def main() -> None:
    args = parse_args()
    if args.lambda_decision > 0 and args.decision_loss != "mse":
        raise ValueError(
            "Task-trained gates require decision_loss=mse (convex inference action); "
            "select their training loss with --task_loss_type."
        )
    set_seed(args.seed)
    cache_dir, output_dir = Path(args.cache_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "args.json", vars(args))
    cache_hashes = {
        name: hashlib.sha256((cache_dir / name).read_bytes()).hexdigest()
        for name in ("metadata.json", "train.pt", "valid.pt", "test.pt")
    }
    save_json(output_dir / "cache_sha256.json", cache_hashes)
    train, valid, test = (load_split(cache_dir, split) for split in ("train", "valid", "test"))
    train_features = build_features(train, args.feature_ablation)
    if args.feature_ablation == "shuffled_uncertainty":
        generator = torch.Generator().manual_seed(args.seed)
        train_features = shuffle_uncertainty_columns(train_features, generator)
    scaler = FeatureScaler.fit(train_features)
    features = {
        "train": scaler.transform(train_features),
        "valid": scaler.transform(build_features(valid, args.feature_ablation)),
        "test": scaler.transform(build_features(test, args.feature_ablation)),
    }
    if args.feature_ablation == "shuffled_uncertainty":
        generator = torch.Generator().manual_seed(args.seed + 1)
        features["valid"] = scaler.transform(shuffle_uncertainty_columns(build_features(valid), generator))
        generator = torch.Generator().manual_seed(args.seed + 2)
        features["test"] = scaler.transform(shuffle_uncertainty_columns(build_features(test), generator))
    raw_votes = {
        split: pairwise_utility_votes(
            cache, args.utility_loss, args.tie_epsilon, args.huber_delta, args.vote_mode
        )
        for split, cache in (("train", train), ("valid", valid), ("test", test))
    }
    votes = dict(raw_votes)
    margin_tau = None
    if args.utility_target_mode == "margin":
        def mean_loss_margin(cache):
            return (point_loss(cache["text_mu_samples"], cache["labels"], "mae").mean(0)
                    - point_loss(cache["av_mu_samples"], cache["labels"], "mae").mean(0))
        margin_tau = float(mean_loss_margin(train).abs().median())
        if margin_tau < 1e-6:
            margin_tau = 1.0
        for split, cache in (("train", train), ("valid", valid)):
            target = torch.sigmoid(mean_loss_margin(cache) / margin_tau)
            votes[split] = (target, torch.ones_like(target))
    else:
        for offset, split in enumerate(("train", "valid")):
            votes[split] = transform_utility_votes(
                *raw_votes[split], mode=args.utility_target_mode,
                seed=args.utility_target_seed + offset,
            )

    def vote_diagnostics(current_votes):
        current_wins, current_trials = current_votes
        supervised = current_trials > 0
        targets = current_wins[supervised] / current_trials[supervised]
        return {
            "num_samples": int(len(current_trials)),
            "num_supervised": int(supervised.sum()),
            "target_mean": round(float(targets.mean()), 6) if len(targets) else None,
            "target_std": round(float(targets.std(unbiased=False)), 6) if len(targets) else None,
            "target_tie_count": int(torch.isclose(targets, torch.tensor(0.5)).sum()),
        }
    dataset = TensorDataset(
        features["train"], votes["train"][0], votes["train"][1],
        train["y_text"], train["y_av"], train["labels"],
        train["aleatoric_var_text"], train["aleatoric_var_av"],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PreferenceRouter(
        input_dim=features["train"].shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_objective, stale = float("inf"), 0
    updates = 0
    training_start = time.perf_counter()
    epoch_records = []

    def preference_objective(output, wins, trials):
        valid = trials > 0
        if not valid.any():
            return output["p_av"].sum() * 0.0
        target = (wins[valid] / trials[valid]).clamp(0, 1)
        return torch.nn.functional.binary_cross_entropy(output["p_av"][valid], target)

    def training_objective(
        output, wins, trials, y_text, y_av, labels,
        aleatoric_var_text, aleatoric_var_av,
    ):
        loss = args.lambda_preference * preference_objective(output, wins, trials)
        decision = (1.0 - output["p_av"]) * y_text + output["p_av"] * y_av
        if args.lambda_decision > 0:
            loss = loss + args.lambda_decision * convex_task_loss(
                output["p_av"], y_text, y_av, labels, args.task_loss_type, args.huber_delta
            )
        if args.lambda_uncertainty > 0:
            loss = loss + args.lambda_uncertainty * uncertainty_routing_loss(
                output["p_av"], aleatoric_var_text, aleatoric_var_av
            )
        return loss

    for epoch in range(1, args.num_train_epochs + 1):
        model.train()
        for (
            batch_features, wins, trials, y_text, y_av, labels,
            aleatoric_var_text, aleatoric_var_av,
        ) in loader:
            output = model(batch_features.to(device))
            loss = training_objective(
                output, wins.to(device), trials.to(device), y_text.to(device),
                y_av.to(device), labels.to(device), aleatoric_var_text.to(device),
                aleatoric_var_av.to(device),
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            updates += 1
        valid_output = posterior_outputs(model, features["valid"], device)
        valid_objective = training_objective(
            valid_output, votes["valid"][0], votes["valid"][1], valid["y_text"],
            valid["y_av"], valid["labels"], valid["aleatoric_var_text"],
            valid["aleatoric_var_av"],
        )
        valid_objective_value = float(valid_objective)
        epoch_records.append({"epoch": epoch, "updates": updates,
                              "valid_objective": valid_objective_value})
        print(f"epoch={epoch} updates={updates} valid_objective={valid_objective_value:.8f}", flush=True)
        if valid_objective_value < best_objective - 1e-6:
            best_objective, stale = valid_objective_value, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "scaler": scaler.state_dict(),
                    "feature_names": feature_names_for_ablation(args.feature_ablation),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "router_type": "deterministic",
                    "feature_ablation": args.feature_ablation,
                    "utility_target_mode": args.utility_target_mode,
                    "utility_target_seed": args.utility_target_seed,
                    "lambda_uncertainty": args.lambda_uncertainty,
                    "uncertainty_source": "aleatoric",
                    "epoch": epoch,
                    "task_loss_type": args.task_loss_type,
                }, output_dir / "arbitrator.pt"
            )
        else:
            stale += 1
            if stale >= args.early_stopping_patience:
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_start
    checkpoint = torch.load(output_dir / "arbitrator.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    valid_output = posterior_outputs(model, features["valid"], device)
    test_output = posterior_outputs(model, features["test"], device)
    fixed_alpha, fixed_valid_loss = fixed_alpha_search(
        valid, args.decision_loss, args.utility_loss, args.huber_delta
    )
    preference_weight_calibration = {}
    valid_action_weight = valid_output["p_av"]
    test_action_weight = test_output["p_av"]
    if args.calibrate_preference_weight:
        if args.decision_loss != "mse":
            raise ValueError("Preference-weight calibration currently requires --decision_loss mse")
        slope, bias, valid_weight_loss = fit_preference_weight_calibration(
            valid_output["p_av"], valid["y_text"], valid["y_av"], valid["labels"],
            args.utility_loss, args.huber_delta,
        )
        valid_action_weight = calibrate_preference_weight(valid_output["p_av"], slope, bias)
        test_action_weight = calibrate_preference_weight(test_output["p_av"], slope, bias)
        preference_weight_calibration = {
            "slope": round(slope, 6),
            "bias": round(bias, 6),
            "valid_loss": round(valid_weight_loss, 6),
            "valid_weight_mean": round(float(valid_action_weight.mean()), 6),
            "test_weight_mean": round(float(test_action_weight.mean()), 6),
        }
    valid_cflaua_base = loss_aware_action(
        valid, valid_action_weight, args.decision_loss, args.huber_delta
    )
    test_cflaua_base = loss_aware_action(
        test, test_action_weight, args.decision_loss, args.huber_delta
    )
    valid_cflaua = valid_cflaua_base
    test_cflaua = test_cflaua_base
    valid_predictions = {
        "text": valid["y_text"],
        "av": valid["y_av"],
        "equal": loss_aware_action(valid, torch.full_like(valid["labels"], 0.5), args.decision_loss, args.huber_delta),
        "fixed_alpha": loss_aware_action(
            valid, torch.full_like(valid["labels"], fixed_alpha), args.decision_loss, args.huber_delta
        ),
        "cflaua": valid_cflaua,
    }
    raw_predictions = {
        "text": test["y_text"],
        "av": test["y_av"],
        "equal": loss_aware_action(test, torch.full_like(test["labels"], 0.5), args.decision_loss, args.huber_delta),
        "fixed_alpha": loss_aware_action(test, torch.full_like(test["labels"], fixed_alpha), args.decision_loss, args.huber_delta),
        "cflaua": test_cflaua,
    }
    text_error = point_loss(test["y_text"], test["labels"], args.decision_loss, args.huber_delta)
    av_error = point_loss(test["y_av"], test["labels"], args.decision_loss, args.huber_delta)
    raw_predictions["oracle"] = torch.where(av_error < text_error, test["y_av"], test["y_text"])
    action_scales = {}
    predictions = dict(raw_predictions)
    if args.calibrate_action_scale:
        for name, valid_prediction in valid_predictions.items():
            scale, valid_loss = fit_action_scale(
                valid_prediction, valid["labels"], args.utility_loss, args.huber_delta
            )
            action_scales[name] = {"scale": round(scale, 6), "valid_loss": round(valid_loss, 6)}
            predictions[name] = scale * raw_predictions[name]
    summary = {
        "best_valid_objective": round(best_objective, 6),
        "training_record": {"best_epoch": checkpoint["epoch"], "epochs_completed": epoch,
                            "optimizer_updates": updates, "training_seconds": training_seconds,
                            "task_loss_type": args.task_loss_type},
        "utility_target_protocol": {
            "mode": args.utility_target_mode,
            "margin_tau": margin_tau,
            "seed": args.utility_target_seed,
            "train_raw": vote_diagnostics(raw_votes["train"]),
            "train_effective": vote_diagnostics(votes["train"]),
            "valid_raw": vote_diagnostics(raw_votes["valid"]),
            "valid_effective": vote_diagnostics(votes["valid"]),
        },
        "fixed_alpha": round(fixed_alpha, 4),
        "fixed_alpha_valid_loss": round(fixed_valid_loss, 6),
        "valid_preference": preference_metrics(valid, valid_output, *votes["valid"], args.utility_loss, args.huber_delta),
        "test_preference": preference_metrics(test, test_output, *votes["test"], args.utility_loss, args.huber_delta),
        "action_scale_calibration": action_scales,
        "preference_weight_calibration": preference_weight_calibration,
        "test_predictions_raw": {
            name: evaluate_predictions(test, pred, args.dataset_name) for name, pred in raw_predictions.items()
        },
        "test_predictions": {name: evaluate_predictions(test, pred, args.dataset_name) for name, pred in predictions.items()},
    }
    save_json(output_dir / "metrics.json", summary)
    save_json(output_dir / "training_history.json", epoch_records)
    scale = action_scales.get("cflaua", {}).get("scale", 1.0)
    save_json(output_dir / "pfc_parameters.json", {
        "fitting_split": "official_validation", "selection_loss": args.utility_loss,
        "preference_map": preference_weight_calibration, "output_scale": scale,
    })
    for split, cache, router_output, weights in (
        ("valid", valid, valid_output, valid_action_weight),
        ("test", test, test_output, test_action_weight),
    ):
        raw = loss_aware_action(cache, router_output["p_av"], args.decision_loss, args.huber_delta)
        mapped = loss_aware_action(cache, weights, args.decision_loss, args.huber_delta)
        full = mapped * scale
        with (output_dir / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["index", "label", "y_text", "y_av", "p_av", "action_weight",
                             "pred_raw", "pred_map_only", "pred_full", "cflaua"])
            writer.writerows(zip(
                cache["indices"].tolist(), cache["labels"].tolist(), cache["y_text"].tolist(),
                cache["y_av"].tolist(), router_output["p_av"].tolist(), weights.tolist(),
                raw.tolist(), mapped.tolist(), full.tolist(), full.tolist(),
            ))
    with (output_dir / "samples_test.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "index", "label", "y_text", "y_av", "p_av", "action_weight",
            "cflaua_raw", *predictions.keys(),
        ])
        for row in zip(
            test["indices"].tolist(), test["labels"].tolist(), test["y_text"].tolist(), test["y_av"].tolist(),
            test_output["p_av"].tolist(), test_action_weight.tolist(),
            raw_predictions["cflaua"].tolist(),
            *(pred.tolist() for pred in predictions.values()),
        ):
            writer.writerow(row)
    print(summary)


if __name__ == "__main__":
    main()
