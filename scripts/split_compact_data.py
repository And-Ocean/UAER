from __future__ import annotations

import argparse
import gc
import pickle
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.data import load_processed_data


def dump_pickle(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def modality_payload(payload: dict, prefix: str) -> dict:
    return {
        key: value
        for key, value in payload.items()
        if key == prefix or key.startswith(f"{prefix}_")
    }


def text_payload(payload: dict) -> dict:
    excluded = {
        key
        for key in payload
        if key in {"audio", "vision", "text", "__metadata__"}
        or key.startswith("audio_")
        or key.startswith("vision_")
    }
    return {key: value for key, value in payload.items() if key not in excluded}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove unused text hidden states and split compact data by split/modality."
    )
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir)
    metadata_path = output / "metadata.pkl"
    if metadata_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output}; pass --overwrite to replace it")

    # Pickle cannot be read partially. This is the only full-file load required
    # to migrate the existing compact artifact into independently loadable files.
    source = load_processed_data(args.input_path)
    source_metadata = dict(source.get("metadata", {}))
    manifest = {
        "format": "cflaua_split_modality_pickle",
        "version": 1,
        "source": str(Path(args.input_path).resolve()),
        "metadata": {
            **source_metadata,
            "split_modality_storage": True,
            "unused_text_hidden_removed": True,
        },
        "splits": {},
    }

    for split in ("train", "valid", "test"):
        payload = source[split]
        split_text = text_payload(payload)
        split_audio = modality_payload(payload, "audio")
        split_vision = modality_payload(payload, "vision")
        if not {"text_bert", "regression_labels"}.issubset(split_text):
            raise ValueError(f"Missing required text/common fields in split={split}")
        if "audio" not in split_audio or "vision" not in split_vision:
            raise ValueError(f"Missing compact A/V features in split={split}")

        dump_pickle(output / split / "text.pkl", split_text)
        dump_pickle(output / split / "audio.pkl", split_audio)
        dump_pickle(output / split / "vision.pkl", split_vision)
        manifest["splits"][split] = {
            "num_samples": len(split_text["regression_labels"]),
            "text_keys": sorted(split_text),
            "audio_keys": sorted(split_audio),
            "vision_keys": sorted(split_vision),
        }
        del source[split], payload, split_text, split_audio, split_vision
        gc.collect()
        print(f"Wrote {split}", flush=True)

    dump_pickle(metadata_path, manifest)
    print(output.resolve())


if __name__ == "__main__":
    main()
