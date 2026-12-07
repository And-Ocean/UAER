#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

CONFIG_PATH="${1:?Usage: bash scripts/run_pipeline.sh configs/DATASET.env [GPU_ID|cpu]}"
GPU_ID="${2:-0}"
if [[ "${GPU_ID}" == cpu ]]; then
  GPU_ID=""
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Configuration not found: ${CONFIG_PATH}" >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "${CONFIG_PATH}"
set +a

for name in RUN_NAME DATASET_NAME DATA_PATH MODEL_NAME_OR_PATH; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing ${name} in ${CONFIG_PATH}" >&2
    exit 2
  fi
done
if [[ ! -e "${DATA_PATH}" && ! -f "${RAW_DATA:-}" ]]; then
  echo "Supply an existing DATA_PATH or an asynchronous RAW_DATA pickle." >&2
  exit 2
fi
if [[ ! -d "${MODEL_NAME_OR_PATH}" ]]; then
  echo "Text model not found: ${MODEL_NAME_OR_PATH}" >&2
  exit 2
fi
if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
  echo "Configuration OK: ${DATASET_NAME}, data=${DATA_PATH}, model=${MODEL_NAME_OR_PATH}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
# Keep cross-fitted seed counts modality-specific.  The router cache supports
# asymmetric text/A-V ensembles and this avoids an OOF/final epistemic shift.
DEFAULT_OOF_SEEDS="${OOF_SEEDS:-42 43 44 45 46}"
OOF_TEXT_SEEDS="${OOF_TEXT_SEEDS:-${DEFAULT_OOF_SEEDS}}"
OOF_AV_SEEDS="${OOF_AV_SEEDS:-${DEFAULT_OOF_SEEDS}}"
FINAL_TEXT_SEEDS="${FINAL_TEXT_SEEDS:-${OOF_TEXT_SEEDS}}"
FINAL_AV_SEEDS="${FINAL_AV_SEEDS:-${OOF_AV_SEEDS}}"
ROUTER_SEEDS="${ROUTER_SEEDS:-42 43 44 45 46}"
NUM_FOLDS="${NUM_FOLDS:-5}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
PATIENCE="${PATIENCE:-5}"
CACHE_NUM_WORKERS="${CACHE_NUM_WORKERS:-0}"
read -r -a TEXT_ARGS <<< "${TEXT_EXPERT_ARGS:-}"
read -r -a AV_ARGS <<< "${AV_EXPERT_ARGS:-}"
ROUTER_ARGS=(--utility_loss mae --decision_loss mse --vote_mode effective_cartesian
             --calibrate_action_scale --calibrate_preference_weight)

CHECKPOINT_ROOT="artifacts/checkpoints/${RUN_NAME}"
CACHE_DIR="artifacts/cache/${RUN_NAME}/arbitration"
RESULT_DIR="artifacts/results/${RUN_NAME}/preference_only"

if [[ ! -e "${DATA_PATH}" ]]; then
  echo "[1/5] Preparing compact data: ${DATA_PATH}"
  read -r -a EXPECTED_SPLITS_ARRAY <<< "${EXPECTED_SPLITS:-}"
  PREPARE_ARGS=(--text_model "${MODEL_NAME_OR_PATH}")
  if [[ "${#EXPECTED_SPLITS_ARRAY[@]}" -eq 3 ]]; then
    PREPARE_ARGS+=(--expected_splits "${EXPECTED_SPLITS_ARRAY[@]}")
  fi
  "${PYTHON_BIN}" scripts/prepare_data.py --input_path "${RAW_DATA}" --output_path "${DATA_PATH}" "${PREPARE_ARGS[@]}"
else
  echo "[1/5] Reusing compact data: ${DATA_PATH}"
fi

echo "[2/5] Training cross-fitted experts"
for ((fold=0; fold<NUM_FOLDS; fold++)); do
  for seed in ${OOF_TEXT_SEEDS}; do
    text_out="${CHECKPOINT_ROOT}/crossfit/text/fold_${fold}/seed_${seed}"
    if [[ ! -f "${text_out}/model.pt" || ! -f "${text_out}/metrics_oof_holdout.json" ]]; then
      "${PYTHON_BIN}" scripts/train_text_expert.py \
        --data_path "${DATA_PATH}" --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --dataset_name "${DATASET_NAME}" --output_dir "${text_out}" \
        --fold_id "${fold}" --num_folds "${NUM_FOLDS}" --seed "${seed}" \
        --num_train_epochs "${NUM_EPOCHS}" --early_stopping_patience "${PATIENCE}" \
        "${TEXT_ARGS[@]}"
    fi
  done
  for seed in ${OOF_AV_SEEDS}; do
    av_out="${CHECKPOINT_ROOT}/crossfit/av/fold_${fold}/seed_${seed}"
    if [[ ! -f "${av_out}/model.pt" || ! -f "${av_out}/metrics_oof_holdout.json" ]]; then
      "${PYTHON_BIN}" scripts/train_av_expert.py \
        --data_path "${DATA_PATH}" --dataset_name "${DATASET_NAME}" \
        --output_dir "${av_out}" --fold_id "${fold}" --num_folds "${NUM_FOLDS}" \
        --seed "${seed}" --num_train_epochs "${NUM_EPOCHS}" \
        --early_stopping_patience "${PATIENCE}" "${AV_ARGS[@]}"
    fi
  done
done

echo "[3/5] Training final experts"
for seed in ${FINAL_TEXT_SEEDS}; do
  out="${CHECKPOINT_ROOT}/final/text/seed_${seed}"
  if [[ ! -f "${out}/model.pt" || ! -f "${out}/metrics_test.json" ]]; then
    "${PYTHON_BIN}" scripts/train_text_expert.py \
      --data_path "${DATA_PATH}" --model_name_or_path "${MODEL_NAME_OR_PATH}" \
      --dataset_name "${DATASET_NAME}" --output_dir "${out}" --seed "${seed}" \
      --num_train_epochs "${NUM_EPOCHS}" --early_stopping_patience "${PATIENCE}" \
      "${TEXT_ARGS[@]}"
  fi
done
for seed in ${FINAL_AV_SEEDS}; do
  out="${CHECKPOINT_ROOT}/final/av/seed_${seed}"
  if [[ ! -f "${out}/model.pt" || ! -f "${out}/metrics_test.json" ]]; then
    "${PYTHON_BIN}" scripts/train_av_expert.py \
      --data_path "${DATA_PATH}" --dataset_name "${DATASET_NAME}" \
      --output_dir "${out}" --seed "${seed}" --num_train_epochs "${NUM_EPOCHS}" \
      --early_stopping_patience "${PATIENCE}" "${AV_ARGS[@]}"
  fi
done

echo "[4/5] Building OOF arbitration cache"
if [[ -f "${CACHE_DIR}/metadata.json" && -f "${CACHE_DIR}/train.pt" \
      && -f "${CACHE_DIR}/valid.pt" && -f "${CACHE_DIR}/test.pt" ]]; then
  echo "Reusing completed cache: ${CACHE_DIR}"
else
  "${PYTHON_BIN}" scripts/build_cache.py \
    --data_path "${DATA_PATH}" \
    --text_oof_root "${CHECKPOINT_ROOT}/crossfit/text" \
    --av_oof_root "${CHECKPOINT_ROOT}/crossfit/av" \
    --text_final_root "${CHECKPOINT_ROOT}/final/text" \
    --av_final_root "${CHECKPOINT_ROOT}/final/av" \
    --output_dir "${CACHE_DIR}" --num_folds "${NUM_FOLDS}" \
    --num_workers "${CACHE_NUM_WORKERS}" --train_cache_mode oof
fi

echo "[5/5] Training and ensembling arbitrators"
for seed in ${ROUTER_SEEDS}; do
  out="${RESULT_DIR}/seed_${seed}"
  if [[ ! -f "${out}/metrics.json" ]]; then
    "${PYTHON_BIN}" scripts/train_arbitrator.py \
      --cache_dir "${CACHE_DIR}" --output_dir "${out}" \
      --dataset_name "${DATASET_NAME}" --seed "${seed}" "${ROUTER_ARGS[@]}"
  fi
done
"${PYTHON_BIN}" scripts/summarize_results.py --run_root "${RESULT_DIR}" --dataset_name "${DATASET_NAME}"

echo "Complete: ${RESULT_DIR}/ensemble_metrics.json"
