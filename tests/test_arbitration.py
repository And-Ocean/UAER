from __future__ import annotations

import torch

from cflaua.arbitration import (
    PreferenceRouter,
    FEATURE_NAMES,
    build_features,
    mixture_huber_action,
    mixture_mean,
    mixture_median,
    pairwise_utility_votes,
    transform_utility_votes,
    uncertainty_routing_loss,
    convex_task_loss,
)
from cflaua.data import make_crossfit_split
from cflaua.metrics import compute_regression_metrics
from cflaua.training import fit_variance_calibration


def test_convex_task_losses_match_torch_and_freeze_expert_inputs():
    for loss_type in ("mae", "huber", "mse"):
        router = PreferenceRouter(input_dim=8, hidden_dim=16, dropout=0)
        p = router(torch.randn(4, 8))["p_av"]
        text = torch.tensor([-1.0, 0.3, 0.8, 2.0], requires_grad=True)
        av = torch.tensor([1.0, -0.4, 1.5, -2.0], requires_grad=True)
        labels = torch.tensor([0.6, -0.2, 0.5, -0.1])
        z = (1-p)*text + p*av
        expected = {"mae": torch.nn.functional.l1_loss,
                    "huber": torch.nn.functional.huber_loss,
                    "mse": torch.nn.functional.mse_loss}[loss_type](z, labels)
        result = convex_task_loss(p, text, av, labels, loss_type)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.backward()
        assert text.grad is None and av.grad is None
        gradients = [value.grad for value in router.parameters()]
        assert all(value is not None and torch.isfinite(value).all() for value in gradients)
        assert any(value.abs().sum() > 0 for value in gradients)


def test_convex_task_loss_default_preserves_mse_value_and_gate_gradient():
    p = torch.tensor([0.2, 0.7], requires_grad=True)
    text, av, labels = torch.tensor([-1., .4]), torch.tensor([.6, -.5]), torch.tensor([.1, -.2])
    old = (((1-p)*text + p*av - labels).square()).mean()
    new = convex_task_loss(p, text, av, labels)
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(old, p)[0], torch.autograd.grad(new, p)[0], rtol=0, atol=0)


def test_crossfit_holdouts_partition_dataset() -> None:
    holdouts = []
    for fold in range(5):
        split = make_crossfit_split(103, fold, 5)
        assert not set(split.holdout_indices) & set(split.train_indices)
        assert not set(split.holdout_indices) & set(split.inner_valid_indices)
        holdouts.extend(split.holdout_indices.tolist())
    assert sorted(holdouts) == list(range(103))


def test_pairwise_votes_identify_better_av_expert() -> None:
    cache = {
        "labels": torch.tensor([1.0, -1.0]),
        "text_mu_samples": torch.tensor([[0.0, 0.0], [0.2, -0.1]]),
        "av_mu_samples": torch.tensor([[0.9, -0.9], [1.1, -1.1]]),
    }
    wins, trials = pairwise_utility_votes(cache, "mae")
    assert torch.equal(wins, trials)
    assert torch.equal(trials, torch.tensor([2.0, 2.0]))

    cartesian_wins, cartesian_trials = pairwise_utility_votes(cache, "mae", vote_mode="cartesian")
    assert torch.equal(cartesian_wins, cartesian_trials)
    assert torch.equal(cartesian_trials, torch.tensor([4.0, 4.0]))

    effective_wins, effective_trials = pairwise_utility_votes(cache, "mae", vote_mode="effective_cartesian")
    assert torch.equal(effective_wins, effective_trials)
    assert torch.equal(effective_trials, torch.tensor([2.0, 2.0]))


def test_shuffled_utility_votes_preserve_distribution_and_are_reproducible() -> None:
    wins = torch.tensor([0.0, 1.0, 3.0, 2.0, 0.0])
    trials = torch.tensor([1.0, 2.0, 4.0, 2.0, 0.0])
    shuffled_wins, shuffled_trials = transform_utility_votes(
        wins, trials, mode="shuffled", seed=17
    )
    repeated_wins, repeated_trials = transform_utility_votes(
        wins, trials, mode="shuffled", seed=17
    )
    assert torch.equal(shuffled_wins, repeated_wins)
    assert torch.equal(shuffled_trials, repeated_trials)
    assert sorted(zip(shuffled_wins.tolist(), shuffled_trials.tolist())) == sorted(
        zip(wins.tolist(), trials.tolist())
    )
    assert not torch.equal(shuffled_wins, wins)


def test_hard_utility_votes_exclude_target_ties() -> None:
    wins = torch.tensor([0.0, 1.0, 3.0, 2.0, 0.0])
    trials = torch.tensor([2.0, 2.0, 4.0, 2.0, 0.0])
    hard_wins, hard_trials = transform_utility_votes(wins, trials, mode="hard")
    assert torch.equal(hard_wins, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0]))
    assert torch.equal(hard_trials, torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0]))


def test_preference_router_has_gradients() -> None:
    model = PreferenceRouter(input_dim=len(FEATURE_NAMES), hidden_dim=16)
    output = model(torch.randn(6, len(FEATURE_NAMES)))
    loss = torch.nn.functional.binary_cross_entropy(
        output["p_av"], torch.tensor([1.0, 0.25, 0.75, 0.0, 0.5, 1.0])
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_feature_ablation_removes_requested_uncertainty_fields() -> None:
    cache = {
        "y_text": torch.tensor([0.1, 0.2]),
        "y_av": torch.tensor([0.3, 0.4]),
        "aleatoric_var_text": torch.ones(2),
        "epistemic_var_text": torch.ones(2),
        "aleatoric_var_av": torch.ones(2),
        "epistemic_var_av": torch.ones(2),
    }
    assert build_features(cache, "full").shape == (2, len(FEATURE_NAMES))
    assert build_features(cache, "means").shape == (2, 2)
    assert build_features(cache, "no_aleatoric").shape == (2, 6)
    assert build_features(cache, "no_epistemic").shape == (2, 6)
    assert build_features(cache, "no_uncertainty").shape == (2, 4)
    assert build_features(cache, "no_expert_means").shape == (2, 6)
    assert build_features(cache, "no_explicit_disagreement").shape == (2, 6)


def test_loss_aware_actions_have_expected_limits() -> None:
    weight = torch.tensor([0.0, 1.0, 0.5])
    text = torch.tensor([-1.0, -1.0, -2.0])
    av = torch.tensor([1.0, 1.0, 2.0])
    variance = torch.full((3,), 0.01)
    mean = mixture_mean(weight, text, av)
    median = mixture_median(weight, text, av, variance, variance)
    huber = mixture_huber_action(weight, text, av, variance, variance)
    assert torch.allclose(mean[:2], torch.tensor([-1.0, 1.0]))
    assert torch.allclose(median[:2], torch.tensor([-1.0, 1.0]), atol=1e-3)
    assert torch.allclose(huber[:2], torch.tensor([-1.0, 1.0]), atol=1e-3)
    assert abs(float(mean[2])) < 1e-6


def test_sims_metrics_clip_predictions_before_mae_and_corr() -> None:
    metrics = compute_regression_metrics([2.0, -2.0], [1.0, -1.0], "SIMS")
    assert metrics["MAE"] == 0.0
    assert metrics["Corr"] == 1.0


def test_sims_interval_boundaries_match_mmsa_right_closed_bins() -> None:
    metrics = compute_regression_metrics([-0.2, 0.0, 0.1, 0.2], [-0.2, 0.0, 0.1, 0.2], "SIMS")
    assert metrics["Mult_acc_2"] == 1.0
    assert metrics["Mult_acc_3"] == 1.0
    assert metrics["Mult_acc_5"] == 1.0


def test_variance_calibration_finds_nll_optimal_shift() -> None:
    class DummyExpert(torch.nn.Module):
        log_var_shift = 0.0

        def forward(self, labels, **_):
            return {
                "mu": torch.zeros_like(labels),
                "log_var": torch.zeros_like(labels) + self.log_var_shift,
            }

    loader = [{"labels": torch.tensor([2.0, -2.0])}]
    shift = fit_variance_calibration(DummyExpert(), loader, torch.device("cpu"))
    assert abs(shift - float(torch.log(torch.tensor(4.0)))) < 1e-6


def test_uncertainty_routing_loss_prefers_lower_uncertainty_expert() -> None:
    text_uncertainty = torch.tensor([0.1, 0.8])
    av_uncertainty = torch.tensor([0.9, 0.2])
    correct_routing = torch.tensor([0.0, 1.0])
    reversed_routing = 1.0 - correct_routing

    assert uncertainty_routing_loss(
        correct_routing, text_uncertainty, av_uncertainty
    ) < uncertainty_routing_loss(
        reversed_routing, text_uncertainty, av_uncertainty
    )
