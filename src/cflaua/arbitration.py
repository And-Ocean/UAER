from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


FEATURE_NAMES = (
    "y_text",
    "y_av",
    "aleatoric_var_text",
    "epistemic_var_text",
    "aleatoric_var_av",
    "epistemic_var_av",
    "expert_abs_disagreement",
    "expert_sign_conflict",
)

FEATURE_ABLATIONS = {
    "full": tuple(range(len(FEATURE_NAMES))),
    "means": (0, 1),
    "means_disagreement": (0, 1, 6, 7),
    "no_expert_means": (2, 3, 4, 5, 6, 7),
    "no_aleatoric": (0, 1, 3, 5, 6, 7),
    "no_epistemic": (0, 1, 2, 4, 6, 7),
    "no_uncertainty": (0, 1, 6, 7),
    "no_explicit_disagreement": (0, 1, 2, 3, 4, 5),
}


def point_loss(prediction: torch.Tensor, target: torch.Tensor, loss_type: str, huber_delta: float = 1.0) -> torch.Tensor:
    error = prediction - target
    if loss_type == "mae":
        return error.abs()
    if loss_type == "mse":
        return error.square()
    if loss_type == "huber":
        absolute = error.abs()
        return torch.where(absolute <= huber_delta, 0.5 * error.square(), huber_delta * (absolute - 0.5 * huber_delta))
    raise ValueError(f"Unsupported utility loss={loss_type!r}")


def uncertainty_routing_loss(
    p_av: torch.Tensor,
    uncertainty_text: torch.Tensor,
    uncertainty_av: torch.Tensor,
) -> torch.Tensor:
    """EUAR-style penalty for assigning weight to an uncertain expert."""
    return ((1.0 - p_av) * uncertainty_text + p_av * uncertainty_av).mean()


def convex_task_loss(p_av, y_text, y_av, labels, loss_type="mse", huber_delta=1.0):
    """Train a convex action gate without changing its inference action family."""
    prediction = (1.0 - p_av) * y_text.detach() + p_av * y_av.detach()
    return point_loss(prediction, labels.detach(), loss_type, huber_delta).mean()


def build_features(cache: dict[str, torch.Tensor], ablation: str = "full") -> torch.Tensor:
    if ablation not in FEATURE_ABLATIONS and ablation != "shuffled_uncertainty":
        raise ValueError(f"Unsupported feature ablation={ablation!r}")
    y_text, y_av = cache["y_text"].float(), cache["y_av"].float()
    features = torch.stack(
        [
            y_text,
            y_av,
            cache["aleatoric_var_text"].float(),
            cache["epistemic_var_text"].float(),
            cache["aleatoric_var_av"].float(),
            cache["epistemic_var_av"].float(),
            (y_text - y_av).abs(),
            (torch.sign(y_text) != torch.sign(y_av)).float(),
        ],
        dim=1,
    )
    indices = FEATURE_ABLATIONS["full" if ablation == "shuffled_uncertainty" else ablation]
    return features[:, indices]


def feature_names_for_ablation(ablation: str = "full") -> tuple[str, ...]:
    if ablation not in FEATURE_ABLATIONS and ablation != "shuffled_uncertainty":
        raise ValueError(f"Unsupported feature ablation={ablation!r}")
    indices = FEATURE_ABLATIONS["full" if ablation == "shuffled_uncertainty" else ablation]
    return tuple(FEATURE_NAMES[index] for index in indices)


def pairwise_utility_votes(
    cache: dict[str, torch.Tensor],
    loss_type: str = "mae",
    tie_epsilon: float = 1e-4,
    huber_delta: float = 1.0,
    vote_mode: str = "matched",
) -> tuple[torch.Tensor, torch.Tensor]:
    target = cache["labels"].float()
    text = cache["text_mu_samples"].float()
    av = cache["av_mu_samples"].float()
    if vote_mode == "matched":
        if text.shape[0] != av.shape[0]:
            raise ValueError("Matched utility votes require equal text and A/V ensemble sizes")
        text_loss = point_loss(text, target, loss_type, huber_delta)
        av_loss = point_loss(av, target, loss_type, huber_delta)
    elif vote_mode in {"cartesian", "effective_cartesian"}:
        text_loss = point_loss(text[:, None, :], target, loss_type, huber_delta)
        av_loss = point_loss(av[None, :, :], target, loss_type, huber_delta)
    else:
        raise ValueError(f"Unsupported vote_mode={vote_mode!r}")
    advantage = text_loss - av_loss
    decisive = advantage.abs() > tie_epsilon
    reduce_dims = tuple(range(advantage.ndim - 1))
    wins = ((advantage > tie_epsilon) & decisive).sum(dim=reduce_dims).float()
    trials = decisive.sum(dim=reduce_dims).float()
    if vote_mode == "effective_cartesian":
        effective_size = float(min(text.shape[0], av.shape[0]))
        decisive_fraction = trials / float(text.shape[0] * av.shape[0])
        effective_trials = decisive_fraction * effective_size
        win_rate = wins / trials.clamp(min=1.0)
        wins = win_rate * effective_trials
        trials = effective_trials
    return wins, trials


def transform_utility_votes(
    wins: torch.Tensor,
    trials: torch.Tensor,
    mode: str = "soft",
    seed: int = 2026,
    tie_tolerance: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform utility supervision while leaving experts and inputs fixed."""
    if wins.shape != trials.shape:
        raise ValueError("wins and trials must have identical shapes")
    if mode == "soft":
        return wins.clone(), trials.clone()
    if mode == "shuffled":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        permutation = torch.randperm(len(wins), generator=generator)
        return wins[permutation].clone(), trials[permutation].clone()
    if mode == "hard":
        soft_target = wins / trials.clamp(min=1.0)
        supervised = (trials > 0) & ((soft_target - 0.5).abs() > tie_tolerance)
        hard_target = (soft_target > 0.5).to(wins.dtype)
        hard_trials = supervised.to(trials.dtype)
        return hard_target * hard_trials, hard_trials
    raise ValueError(f"Unsupported utility target mode={mode!r}")


@dataclass(frozen=True)
class FeatureScaler:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, features: torch.Tensor) -> "FeatureScaler":
        mean = features.mean(0)
        std = features.std(0, unbiased=False)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        return cls(mean, std)

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.mean) / self.std

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "std": self.std}


class PreferenceRouter(nn.Module):
    """Deterministic A/V action-weight router from relative-expert evidence."""

    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"p_av": torch.sigmoid(self.network(features).squeeze(-1))}


def _normal_cdf(value: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(value / np.sqrt(2.0)))


def _normal_pdf(value: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * value.square()) / np.sqrt(2.0 * np.pi)


def mixture_mean(weight_av, mu_text, mu_av, var_text=None, var_av=None) -> torch.Tensor:
    return (1.0 - weight_av) * mu_text + weight_av * mu_av


def mixture_median(weight_av, mu_text, mu_av, var_text, var_av, iterations: int = 60) -> torch.Tensor:
    sigma_text = var_text.clamp(min=1e-8).sqrt()
    sigma_av = var_av.clamp(min=1e-8).sqrt()
    lower = torch.minimum(mu_text - 8 * sigma_text, mu_av - 8 * sigma_av)
    upper = torch.maximum(mu_text + 8 * sigma_text, mu_av + 8 * sigma_av)
    for _ in range(iterations):
        middle = (lower + upper) / 2
        cdf = (1 - weight_av) * _normal_cdf((middle - mu_text) / sigma_text)
        cdf += weight_av * _normal_cdf((middle - mu_av) / sigma_av)
        lower = torch.where(cdf < 0.5, middle, lower)
        upper = torch.where(cdf >= 0.5, middle, upper)
    return (lower + upper) / 2


def _normal_huber_gradient(action, mean, sigma, delta) -> torch.Tensor:
    z_low = (action - delta - mean) / sigma
    z_high = (action + delta - mean) / sigma
    middle_prob = _normal_cdf(z_high) - _normal_cdf(z_low)
    middle = (action - mean) * middle_prob + sigma * (_normal_pdf(z_high) - _normal_pdf(z_low))
    return delta * _normal_cdf(z_low) + middle - delta * (1 - _normal_cdf(z_high))


def mixture_huber_action(weight_av, mu_text, mu_av, var_text, var_av, delta: float = 1.0, iterations: int = 60):
    sigma_text = var_text.clamp(min=1e-8).sqrt()
    sigma_av = var_av.clamp(min=1e-8).sqrt()
    lower = torch.minimum(mu_text - 8 * sigma_text, mu_av - 8 * sigma_av)
    upper = torch.maximum(mu_text + 8 * sigma_text, mu_av + 8 * sigma_av)
    for _ in range(iterations):
        middle = (lower + upper) / 2
        gradient = (1 - weight_av) * _normal_huber_gradient(middle, mu_text, sigma_text, delta)
        gradient += weight_av * _normal_huber_gradient(middle, mu_av, sigma_av, delta)
        lower = torch.where(gradient < 0, middle, lower)
        upper = torch.where(gradient >= 0, middle, upper)
    return (lower + upper) / 2


def loss_aware_action(cache: dict[str, torch.Tensor], p_av: torch.Tensor, decision_loss: str, huber_delta: float = 1.0):
    if decision_loss == "mse":
        return mixture_mean(p_av, cache["y_text"], cache["y_av"])
    if decision_loss == "mae":
        return mixture_median(p_av, cache["y_text"], cache["y_av"], cache["total_var_text"], cache["total_var_av"])
    if decision_loss == "huber":
        return mixture_huber_action(
            p_av, cache["y_text"], cache["y_av"], cache["total_var_text"], cache["total_var_av"], huber_delta
        )
    raise ValueError(f"Unsupported decision loss={decision_loss!r}")
