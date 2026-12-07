from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.data import is_async_payload, load_processed_data


def pool_raw_segments(sequence, token_times, lengths, fps):
    pooled = np.zeros((*token_times.shape[:2], sequence.shape[-1]), dtype=np.float32)
    token_mask = np.zeros(token_times.shape[:2], dtype=bool)
    frame_sum = np.zeros((len(sequence), sequence.shape[-1]), dtype=np.float64)
    frame_square_sum = np.zeros_like(frame_sum)
    frame_count = np.asarray(lengths, dtype=np.int64).copy()
    for sample_idx, valid_length in enumerate(frame_count):
        valid = np.asarray(sequence[sample_idx, :valid_length], dtype=np.float64)
        if valid_length:
            frame_sum[sample_idx] = valid.sum(0)
            frame_square_sum[sample_idx] = np.square(valid).sum(0)
        for token_idx, (start, end) in enumerate(token_times[sample_idx]):
            first = max(0, min(int(np.floor(float(start) * fps)), int(valid_length)))
            last = max(first, min(int(np.ceil(float(end) * fps)), int(valid_length)))
            if last > first:
                pooled[sample_idx, token_idx] = sequence[sample_idx, first:last].mean(0)
                token_mask[sample_idx, token_idx] = True
    return pooled, token_mask, frame_sum, frame_square_sum, frame_count


def compact_split(payload: dict, metadata: dict) -> dict:
    if not is_async_payload(payload):
        raise ValueError("Compact conversion expects asynchronous frame-level A/V features")
    times = np.asarray(payload["token_times"], dtype=np.float32)
    result = {
        key: value for key, value in payload.items()
        if key not in {"audio", "vision", "text", "token_times", "audio_lengths", "vision_lengths", "__metadata__"}
    }
    for prefix, default_fps in (("audio", 49.0), ("vision", 5.0)):
        pooled, mask, total, squares, count = pool_raw_segments(
            np.asarray(payload[prefix], dtype=np.float32),
            times,
            np.asarray(payload[f"{prefix}_lengths"], dtype=np.int64),
            float(metadata.get(f"{prefix}_fps", default_fps)),
        )
        result[prefix] = pooled
        result[f"{prefix}_token_mask"] = mask
        result[f"{prefix}_frame_sum"] = total
        result[f"{prefix}_frame_square_sum"] = squares
        result[f"{prefix}_frame_count"] = count
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact asynchronous processed MSA features without changing fold statistics.")
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--text_model", help="Record the local BERT directory, only if it uses the original tokenizer vocabulary.")
    parser.add_argument("--expected_splits", nargs=3, type=int, metavar=("TRAIN", "VALID", "TEST"))
    args = parser.parse_args()
    source = load_processed_data(args.input_path)
    if args.expected_splits is not None:
        actual = tuple(len(source[split]["regression_labels"]) for split in ("train", "valid", "test"))
        expected = tuple(args.expected_splits)
        if actual != expected:
            raise ValueError(f"Split-size mismatch: expected {expected}, got {actual}")
    metadata = dict(source.get("metadata", {}))
    if args.text_model:
        metadata["text_model"] = str(Path(args.text_model).resolve())
    metadata.update(compact_token_features=True, compact_source=str(Path(args.input_path).resolve()))
    result = {"metadata": metadata}
    for split in ("train", "valid", "test"):
        print(f"Compacting {split}...", flush=True)
        result[split] = compact_split(source[split], metadata)
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(output)


if __name__ == "__main__":
    main()
