#!/usr/bin/env bash
# Stage 2: run the paper's official DCASE autoencoder baseline (front mic, seeds 23711-23713)
# with the repository's own reviewed code, unchanged except for storage mode.
#   RELEASE_ROOT=/content/asd3dp_release WORK_ROOT=/content/asd3dp_work bash scripts/reproduce_ae.sh
set -euo pipefail

RELEASE_ROOT="${RELEASE_ROOT:?set RELEASE_ROOT to the extracted Zenodo release}"
WORK_ROOT="${WORK_ROOT:-/content/asd3dp_work}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/ASD3DP}"
COMMIT="${COMMIT:-1c3ab76}"
STORAGE="${STORAGE:-gpu}"          # gpu on a CUDA runtime, memory on CPU
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d "${REPO_ROOT}/.git" ]; then
  git clone https://github.com/LUDO-Lab-Research/ASD3DP.git "${REPO_ROOT}"
fi
git -C "${REPO_ROOT}" checkout --quiet "${COMMIT}"

RUN_DIR="${REPO_ROOT}/runs/dcase_baseline_ae/public_reproduction"
SPLIT_ROOT="${REPO_ROOT}/runs/splits/dcase2026_seed13711"
RAW_ROOT="${RUN_DIR}/work/raw/3DPrinter"
CACHE_ROOT="${RUN_DIR}/work/cache"
OUTPUT_ROOT="${RUN_DIR}/work/outputs"
export WANDB_DIR="${RUN_DIR}/work/wandb" WANDB_MODE=offline WANDB_SILENT=true
mkdir -p "${WANDB_DIR}"

if [ ! -d "${RAW_ROOT}" ]; then
  "${PYTHON_BIN}" "${RUN_DIR}/scripts/stage_split.py" \
    --train-manifest "${SPLIT_ROOT}/run20_train.csv" \
    --test-manifest "${SPLIT_ROOT}/run20_test.csv" \
    --release-root "${RELEASE_ROOT}" \
    --output "${RAW_ROOT}"
fi
# stage_split makes symlinks without checking targets; fail now if any is broken.
broken=$(find "${RAW_ROOT}" -xtype l | wc -l)
if [ "${broken}" -ne 0 ]; then
  echo "ERROR: ${broken} staged links point to missing clips. Check RELEASE_ROOT and the release version." >&2
  exit 1
fi

for seed in 23711 23712 23713; do
  if [ -f "${OUTPUT_ROOT}/seed_${seed}/metrics.json" ]; then
    echo "seed ${seed} already done"; continue
  fi
  "${PYTHON_BIN}" "${RUN_DIR}/src/runner.py" \
    --raw-root "${RAW_ROOT}" --cache-root "${CACHE_ROOT}" \
    --output-dir "${OUTPUT_ROOT}/seed_${seed}" --seed "${seed}" \
    --epochs 100 --batch-size 1024 --learning-rate 0.001 \
    --train-storage "${STORAGE}" \
    --wandb-project asd3dp_dcase_baseline_ae --wandb-mode offline
done
echo "done: outputs in ${OUTPUT_ROOT}"
