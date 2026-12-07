from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import Dataset
from transformers import AutoConfig


DATASET_NAMES = ("auto", "MOSI", "MOSEI", "SIMS", "SIMSV2")
FEATURE_STATS_FILE = "feature_stats.pt"


@dataclass(frozen=True)
class FeatureStats:
    audio_mean: torch.Tensor
    audio_std: torch.Tensor
    vision_mean: torch.Tensor
    vision_std: torch.Tensor

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "audio_mean": self.audio_mean.cpu(),
            "audio_std": self.audio_std.cpu(),
            "vision_mean": self.vision_mean.cpu(),
            "vision_std": self.vision_std.cpu(),
        }


@dataclass(frozen=True)
class CrossFitSplit:
    train_indices: np.ndarray
    inner_valid_indices: np.ndarray
    holdout_indices: np.ndarray


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_split_modality_data(path: Path, modalities: set[str]) -> dict:
    manifest = _load_pickle(path / "metadata.pkl")
    data = {"metadata": manifest.get("metadata", {})}
    for split in ("train", "valid", "test"):
        split_dir = path / split
        payload = _load_pickle(split_dir / "text.pkl")
        if "audio" in modalities:
            payload.update(_load_pickle(split_dir / "audio.pkl"))
        if "vision" in modalities:
            payload.update(_load_pickle(split_dir / "vision.pkl"))
        data[split] = payload
    return data


def load_processed_data(
    path: str | Path,
    modalities: tuple[str, ...] | set[str] = ("text", "audio", "vision"),
) -> dict:
    source = Path(path)
    requested = set(modalities)
    unsupported = requested.difference({"text", "audio", "vision"})
    if unsupported:
        raise ValueError(f"Unsupported modalities: {sorted(unsupported)}")
    if source.is_dir():
        data = _load_split_modality_data(source, requested)
    else:
        data = _load_pickle(source)
    for split in ("train", "valid", "test"):
        if split not in data:
            raise ValueError(f"Missing split={split!r} in {path}")
        required = {"text_bert", "regression_labels"}
        if "audio" in requested:
            required.add("audio")
        if "vision" in requested:
            required.add("vision")
        missing = required.difference(data[split])
        if missing:
            raise ValueError(f"Missing keys in split={split!r}: {sorted(missing)}")
        data[split]["__metadata__"] = data.get("metadata", {})
    return data


def infer_dataset_name(path: str | Path, metadata: dict | None = None, requested: str = "auto") -> str:
    key = requested.upper()
    if key != "AUTO":
        if key not in {"MOSI", "MOSEI", "SIMS", "SIMSV2"}:
            raise ValueError(f"Unsupported dataset_name={requested!r}")
        return key
    metadata = metadata or {}
    probe = " ".join(str(value) for value in (path, metadata.get("dataset", ""), metadata.get("dataset_name", ""))).upper()
    if "SIMSV2" in probe:
        return "SIMSV2"
    if "SIMS" in probe:
        return "SIMS"
    if "MOSEI" in probe:
        return "MOSEI"
    return "MOSI"


def validate_text_model(data: dict, model_name_or_path: str) -> None:
    expected = data.get("metadata", {}).get("text_model")
    if expected:
        expected_path = Path(str(expected)).resolve() if Path(str(expected)).exists() else Path(str(expected))
        actual_path = Path(str(model_name_or_path)).resolve() if Path(str(model_name_or_path)).exists() else Path(str(model_name_or_path))
        if str(expected_path).rstrip("/") != str(actual_path).rstrip("/"):
            raise ValueError(f"Text model mismatch: pkl={expected!r}, requested={model_name_or_path!r}")
    vocab_size = int(AutoConfig.from_pretrained(model_name_or_path).vocab_size)
    for split in ("train", "valid", "test"):
        text = np.asarray(data[split]["text_bert"])
        ids, mask = text[:, 0], text[:, 1] > 0
        if mask.any() and int(ids[mask].max()) >= vocab_size:
            raise ValueError(f"Input ID exceeds vocab for split={split}: max={int(ids[mask].max())}, vocab={vocab_size}")


def is_async_payload(payload: dict) -> bool:
    return {"token_times", "audio_lengths", "vision_lengths"}.issubset(payload)


def _sequence_stats(sequence: np.ndarray, lengths: np.ndarray, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    total = np.zeros(sequence.shape[-1], dtype=np.float64)
    squares = np.zeros(sequence.shape[-1], dtype=np.float64)
    count = 0
    for values, length in zip(sequence, lengths):
        valid = values[: int(length)].astype(np.float64)
        if len(valid) == 0:
            continue
        total += valid.sum(axis=0)
        squares += np.square(valid).sum(axis=0)
        count += len(valid)
    if count == 0:
        raise ValueError("No valid A/V frames found")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
    std[std < eps] = 1.0
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def compute_feature_stats(payload: dict, indices: np.ndarray | None = None, eps: float = 1e-6) -> FeatureStats:
    selector = np.arange(len(payload["regression_labels"])) if indices is None else np.asarray(indices)
    if {"audio_frame_sum", "audio_frame_square_sum", "audio_frame_count"}.issubset(payload):
        def sufficient_stats(prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
            total = np.asarray(payload[f"{prefix}_frame_sum"], dtype=np.float64)[selector].sum(0)
            squares = np.asarray(payload[f"{prefix}_frame_square_sum"], dtype=np.float64)[selector].sum(0)
            count = int(np.asarray(payload[f"{prefix}_frame_count"], dtype=np.int64)[selector].sum())
            if count <= 0:
                raise ValueError(f"No valid {prefix} frames found")
            mean = total / count
            std = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
            std[std < eps] = 1.0
            return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)

        audio_mean, audio_std = sufficient_stats("audio")
        vision_mean, vision_std = sufficient_stats("vision")
        return FeatureStats(audio_mean, audio_std, vision_mean, vision_std)
    audio = np.asarray(payload["audio"], dtype=np.float32)[selector]
    vision = np.asarray(payload["vision"], dtype=np.float32)[selector]
    if is_async_payload(payload):
        audio_lengths = np.asarray(payload["audio_lengths"], dtype=np.int64)[selector]
        vision_lengths = np.asarray(payload["vision_lengths"], dtype=np.int64)[selector]
        audio_mean, audio_std = _sequence_stats(audio, audio_lengths, eps)
        vision_mean, vision_std = _sequence_stats(vision, vision_lengths, eps)
    else:
        def stats(values: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            flat = torch.tensor(values.reshape(-1, values.shape[-1]), dtype=torch.float32)
            mean, std = flat.mean(0), flat.std(0)
            return mean, torch.where(std < eps, torch.ones_like(std), std)
        audio_mean, audio_std = stats(audio)
        vision_mean, vision_std = stats(vision)
    return FeatureStats(audio_mean, audio_std, vision_mean, vision_std)


def save_feature_stats(directory: str | Path, stats: FeatureStats) -> None:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(stats.state_dict(), path / FEATURE_STATS_FILE)


def load_feature_stats(directory: str | Path) -> FeatureStats:
    state = torch.load(Path(directory) / FEATURE_STATS_FILE, map_location="cpu")
    return FeatureStats(**{key: value.float() for key, value in state.items()})


def pool_async_to_tokens(
    sequence: np.ndarray,
    token_times: np.ndarray,
    lengths: np.ndarray,
    fps: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    pooled = np.zeros((*token_times.shape[:2], sequence.shape[-1]), dtype=np.float32)
    for sample_idx in range(len(sequence)):
        valid_length = int(lengths[sample_idx])
        for token_idx, (start, end) in enumerate(token_times[sample_idx]):
            first = max(0, min(int(np.floor(float(start) * fps)), valid_length))
            last = max(first, min(int(np.ceil(float(end) * fps)), valid_length))
            if last > first:
                pooled[sample_idx, token_idx] = ((sequence[sample_idx, first:last].mean(0) - mean) / std).astype(np.float32)
    return pooled


class MsaDataset(Dataset):
    def __init__(
        self,
        payload: dict,
        indices: np.ndarray | None = None,
        feature_stats: FeatureStats | None = None,
        text_only: bool = False,
        lazy_av: bool = False,
    ) -> None:
        selector = np.arange(len(payload["regression_labels"])) if indices is None else np.asarray(indices, dtype=np.int64)
        text = np.asarray(payload["text_bert"])[selector]
        self.input_ids = torch.tensor(text[:, 0], dtype=torch.long)
        self.attention_mask = torch.tensor(text[:, 1], dtype=torch.long)
        self.token_type_ids = torch.tensor(text[:, 2], dtype=torch.long)
        self.labels = torch.tensor(np.asarray(payload["regression_labels"], dtype=np.float32)[selector])
        self.indices = torch.tensor(selector, dtype=torch.long)
        self.audio = self.vision = None
        self._lazy_audio = self._lazy_vision = None
        self._lazy_audio_mask = self._lazy_vision_mask = None
        self._audio_mean = self._audio_std = None
        self._vision_mean = self._vision_std = None
        if not text_only:
            if feature_stats is None:
                raise ValueError("A/V datasets require train-only feature stats")
            # Cache construction evaluates many checkpoints over one large split.
            # For pre-pooled payloads, materializing normalized A/V tensors for the
            # entire split creates several unnecessary full-size copies.  Keep the
            # source arrays and normalize a single sample in __getitem__ instead.
            if lazy_av and not is_async_payload(payload):
                self._lazy_audio = np.asarray(payload["audio"], dtype=np.float32)
                self._lazy_vision = np.asarray(payload["vision"], dtype=np.float32)
                self._lazy_audio_mask = payload.get("audio_token_mask")
                self._lazy_vision_mask = payload.get("vision_token_mask")
                self._audio_mean = feature_stats.audio_mean.numpy()
                self._audio_std = feature_stats.audio_std.numpy()
                self._vision_mean = feature_stats.vision_mean.numpy()
                self._vision_std = feature_stats.vision_std.numpy()
            else:
                audio = np.asarray(payload["audio"], dtype=np.float32)[selector]
                vision = np.asarray(payload["vision"], dtype=np.float32)[selector]
                if is_async_payload(payload):
                    times = np.asarray(payload["token_times"], dtype=np.float32)[selector]
                    metadata = payload.get("__metadata__", {})
                    audio = pool_async_to_tokens(
                        audio, times, np.asarray(payload["audio_lengths"])[selector], float(metadata.get("audio_fps", 49)),
                        feature_stats.audio_mean.numpy(), feature_stats.audio_std.numpy(),
                    )
                    vision = pool_async_to_tokens(
                        vision, times, np.asarray(payload["vision_lengths"])[selector], float(metadata.get("vision_fps", 5)),
                        feature_stats.vision_mean.numpy(), feature_stats.vision_std.numpy(),
                    )
                else:
                    audio = (audio - feature_stats.audio_mean.numpy()) / feature_stats.audio_std.numpy()
                    vision = (vision - feature_stats.vision_mean.numpy()) / feature_stats.vision_std.numpy()
                    if "audio_token_mask" in payload:
                        audio_mask = np.asarray(payload["audio_token_mask"], dtype=bool)[selector]
                        audio[~audio_mask] = 0.0
                    if "vision_token_mask" in payload:
                        vision_mask = np.asarray(payload["vision_token_mask"], dtype=bool)[selector]
                        vision[~vision_mask] = 0.0
                self.audio = torch.tensor(audio, dtype=torch.float32)
                self.vision = torch.tensor(vision, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "token_type_ids": self.token_type_ids[index],
            "labels": self.labels[index],
            "index": self.indices[index],
        }
        if self.audio is not None and self.vision is not None:
            result.update(audio=self.audio[index], vision=self.vision[index])
        elif self._lazy_audio is not None and self._lazy_vision is not None:
            source_index = int(self.indices[index])
            audio = (self._lazy_audio[source_index] - self._audio_mean) / self._audio_std
            vision = (self._lazy_vision[source_index] - self._vision_mean) / self._vision_std
            if self._lazy_audio_mask is not None:
                audio[~np.asarray(self._lazy_audio_mask[source_index], dtype=bool)] = 0.0
            if self._lazy_vision_mask is not None:
                vision[~np.asarray(self._lazy_vision_mask[source_index], dtype=bool)] = 0.0
            result.update(
                audio=torch.from_numpy(np.asarray(audio, dtype=np.float32)),
                vision=torch.from_numpy(np.asarray(vision, dtype=np.float32)),
            )
        return result


def make_crossfit_split(
    num_samples: int,
    fold_id: int,
    num_folds: int,
    fold_seed: int = 2026,
    inner_valid_ratio: float = 0.1,
) -> CrossFitSplit:
    if num_folds < 2 or not 0 <= fold_id < num_folds:
        raise ValueError("Cross-fitting requires num_folds >= 2 and a valid fold_id")
    folds = list(KFold(num_folds, shuffle=True, random_state=fold_seed).split(np.arange(num_samples)))
    outer_train, holdout = folds[fold_id]
    train_indices, inner_valid = train_test_split(
        outer_train,
        test_size=inner_valid_ratio,
        random_state=fold_seed + fold_id,
        shuffle=True,
    )
    return CrossFitSplit(
        np.sort(train_indices),
        np.sort(inner_valid),
        np.sort(holdout),
    )
