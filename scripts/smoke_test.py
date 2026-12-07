"""Exercise the full UAER pipeline with a locally initialized tiny BERT."""
import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[1]


def run(*args, env):
    subprocess.run(args, check=True, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    model = out / "bert"
    torch.manual_seed(7)
    BertModel(BertConfig(vocab_size=128, hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32)).save_pretrained(model)
    rng = np.random.default_rng(7)
    data = {"metadata": {"audio_fps": 1, "vision_fps": 1}}
    for split, size in (("train", 24), ("valid", 12), ("test", 12)):
        ids = rng.integers(4, 100, (size, 6))
        ids[:, [0, -1]] = [101, 102]
        data[split] = {
            "text_bert": np.stack([ids, np.ones_like(ids), np.zeros_like(ids)], axis=1),
            "audio": rng.normal(size=(size, 6, 4)).astype(np.float32),
            "vision": rng.normal(size=(size, 6, 3)).astype(np.float32),
            "token_times": np.broadcast_to(np.stack([np.arange(6), np.arange(1, 7)], axis=1), (size, 6, 2)),
            "audio_lengths": np.full(size, 6),
            "vision_lengths": np.full(size, 6),
            "regression_labels": rng.uniform(-1, 1, size).astype(np.float32),
        }
    dataset = out / "data.pkl"
    with dataset.open("wb") as handle:
        pickle.dump(data, handle)
    run_name = f"smoke_{uuid.uuid4().hex[:12]}"
    env = dict(os.environ, PYTHON_BIN=sys.executable, RAW_DATA=str(dataset),
               DATA_PATH=str(out / "compact.pkl"), CHECK_ONLY="0",
               MODEL_NAME_OR_PATH=str(model), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    config = out / "smoke.local.env"
    config.write_text(
        f"RUN_NAME={run_name}\nDATASET_NAME=SIMS\nNUM_FOLDS=2\nNUM_EPOCHS=1\n"
        'OOF_SEEDS="42 43"\nROUTER_SEEDS="42 43"\n'
        'TEXT_EXPERT_ARGS="--num_workers 0"\n'
        'AV_EXPERT_ARGS="--num_workers 0 --hidden_dim 16 --num_layers 1 --num_heads 2"\n'
    )
    run("bash", "scripts/run_pipeline.sh", str(config), "cpu", env=env)
    results = ROOT / "artifacts/results" / run_name / "preference_only"
    cache = ROOT / "artifacts/cache" / run_name / "arbitration"
    assert json.loads((cache / "metadata.json").read_text())["train_cache_mode"] == "oof"
    predictions = results / "ensemble_predictions.csv"
    assert len(predictions.read_text().splitlines()) == 13
    with predictions.open(newline="") as handle:
        assert all(np.isfinite(float(row["prediction"])) for row in csv.DictReader(handle))
    assert json.loads((results / "ensemble_metrics.json").read_text())["num_router_seeds"] == 2

    changed = out / "changed_cache"
    changed.mkdir()
    for name in ("metadata.json", "train.pt", "valid.pt"):
        (changed / name).write_bytes((cache / name).read_bytes())
    test = torch.load(cache / "test.pt", map_location="cpu", weights_only=True)
    test["labels"] = -test["labels"]
    torch.save(test, changed / "test.pt")
    original, alternate = out / "original_router", out / "changed_router"
    for source, dest in ((cache, original), (changed, alternate)):
        run(sys.executable, "scripts/train_arbitrator.py", "--cache_dir", str(source),
            "--output_dir", str(dest), "--dataset_name", "SIMS", "--num_train_epochs", "2",
            "--decision_loss", "mse", "--vote_mode", "effective_cartesian",
            "--calibrate_action_scale", "--calibrate_preference_weight", env=env)
    before, after = (torch.load(path / "arbitrator.pt", weights_only=True)["model"]
                     for path in (original, alternate))
    for key, value in before.items():
        torch.testing.assert_close(value, after[key], rtol=0, atol=0)
    for section in ("preference_map", "output_scale"):
        before, after = (json.loads((p / "pfc_parameters.json").read_text())[section]
                         for p in (original, alternate))
        assert before == after
    print(f"Smoke test passed: {results}")


if __name__ == "__main__":
    main()
