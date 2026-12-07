# UAER: Utility-Aware Adaptive Expert Routing for Multimodal Sentiment Analysis

UAER trains separate text and audio-visual experts for sentiment regression. Router supervision comes from the fraction of effective cross-seed expert pairs in which the audio-visual expert has lower absolute error. The router learns this relative preference from out-of-fold (OOF) predictions. Preference-to-fusion calibration (PFC) maps each router's preference to a fusion weight and fits an output scale using official validation labels only. Test predictions use the experts trained on the full training split; no OOF expert is used at inference. The final result averages the calibrated predictions from the router seeds.

## Installation

Use Python 3.10 or newer and Bash. Install PyTorch for your platform, then install this package and the test dependency:

```bash
python -m pip install -e . pytest
```

`requirements.txt` records the original CUDA 11.8 environment; it is not required for CPU use.

## Data and model setup

Supply authorized, preprocessed MOSI, MOSEI, SIMS, or SIMSv2 data and a local Hugging Face BERT directory. Use the tokenizer that produced the feature file: uncased English BERT for MOSI/MOSEI and Chinese BERT for SIMS/SIMSv2. This repository does not include datasets, feature extraction models, trained weights, caches, or historical outputs.

Use a trusted pickle with `train`, `valid`, and `test` mappings and optional top-level `metadata`. Each split requires:

| Key | Shape / contents |
| --- | --- |
| `text_bert` | `[N, 3, L]`: token IDs, attention masks, token type IDs |
| `regression_labels` | One sentiment score per sample |
| `audio`, `vision` | Token-aligned `[N, L, D]` arrays, or padded frame sequences `[N, T, D]` |
| `token_times` | `[N, L, 2]` start/end times in seconds, for frame sequences |
| `audio_lengths`, `vision_lengths` | `[N]` valid frame counts, for frame sequences |

For frame sequences, set `metadata.audio_fps` and `metadata.vision_fps` to the actual sampling rates (defaults: 49 and 5). The compact converter pools frames into token spans and retains frame statistics so normalization can be fitted separately in each fold. If metadata records a BERT path from another machine, conversion can record the new local path with `--text_model`; use this only when the tokenizer vocabulary is unchanged. For an already compact dataset, its optional `metadata.text_model` must refer to the local BERT directory or be omitted after verifying tokenizer identity.

## Training and evaluation

From the repository root, choose one template in `configs/`. For an existing token-level pickle or split/modality directory:

```bash
DATA_PATH=/path/to/compact.pkl MODEL_NAME_OR_PATH=/path/to/bert-base-chinese \
  bash scripts/run_pipeline.sh configs/sims.env 0
```

To convert an asynchronous feature pickle before training, supply `RAW_DATA=/path/to/frames.pkl` instead of `DATA_PATH`. For large datasets, especially MOSEI, prepare the compact file on a machine with sufficient RAM: raw pickle conversion loads the full input. Run `python scripts/split_compact_data.py --input_path /path/to/compact.pkl --output_dir /path/to/compact_split` and point `DATA_PATH` at that directory for selective loading. Use `cpu` in place of the GPU ID for CPU execution. Set `CHECK_ONLY=1` to check paths without training. Use a new `RUN_NAME` in a local copy of the config when changing data or hyperparameters; completed stages are reused for the same run name.

The pipeline runs `prepare_data.py` when needed, trains OOF and final experts with `train_text_expert.py` and `train_av_expert.py`, builds aligned caches with `build_cache.py`, then runs `train_arbitrator.py` and `summarize_results.py`. Each Python entry point has a `--help` option. Ensemble outputs are written to `artifacts/results/<run>/preference_only/`; all generated data, checkpoints, and results are local. Different feature extraction, data splits, or pretrained encoders may yield different scores from those reported in the paper.

## Verification

```bash
python -m pytest -q
python scripts/smoke_test.py --output_dir /tmp/uaer-smoke
```

Use a fresh smoke output directory. The CPU smoke test initializes a tiny BERT locally and runs two-fold expert training, OOF cache construction, final experts, two calibrated routers, and their prediction ensemble. It also checks that changing only the test labels does not affect the fitted router or PFC parameters.

No license has been selected for this release candidate.
