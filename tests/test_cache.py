from __future__ import annotations

import torch

import cflaua.cache as cache_module


def _samples(size: int) -> dict[str, torch.Tensor]:
    return {
        "mu_samples": torch.stack([torch.arange(size), torch.arange(size) + 0.1]),
        "log_var_samples": torch.zeros(2, size),
        "labels": torch.arange(size, dtype=torch.float32),
        "indices": torch.arange(size),
    }


def test_build_cache_keeps_only_arbitration_inputs(monkeypatch, tmp_path) -> None:
    data = {
        split: {"regression_labels": torch.arange(size).numpy()}
        for split, size in (("train", 4), ("valid", 3), ("test", 2))
    }
    calls: list[tuple[str, int]] = []

    def collect_oof(root, payload, num_folds, expert_type, *args):
        calls.append((f"oof_{expert_type}", len(payload["regression_labels"])))
        return _samples(len(payload["regression_labels"]))

    def collect_final(root, payload, expert_type, *args):
        calls.append((f"final_{expert_type}", len(payload["regression_labels"])))
        return _samples(len(payload["regression_labels"]))

    monkeypatch.setattr(cache_module, "collect_oof_ensemble", collect_oof)
    monkeypatch.setattr(cache_module, "collect_final_ensemble", collect_final)
    output = cache_module.build_arbitration_cache(
        data, "text_oof", "av_oof", "text_final", "av_final", tmp_path, 5,
        device=torch.device("cpu"),
    )

    assert calls == [
        ("oof_text", 4), ("oof_av", 4),
        ("final_text", 3), ("final_av", 3),
        ("final_text", 2), ("final_av", 2),
    ]
    payload = torch.load(output / "train.pt", weights_only=False)
    assert "pooled_text" not in payload
    assert "text_pooled_samples" not in payload
    assert payload["total_var_text"].shape == (4,)
    assert payload["text_mu_samples"].shape == (2, 4)
