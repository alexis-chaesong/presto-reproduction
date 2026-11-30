#!/usr/bin/env bash
# Evaluate the pretrained PRESTO model (run-326) on one difficulty level.
# Arguments match presto/scripts/eval_full.sh in the official repo; only the level and num_eval are chosen here.
#
# Usage: bash scripts/run_eval.sh <level dir> <num_eval> <opt steps>
#   level dir : obj-0-0 (Level 1), obj-1-1 (Level 2), obj-2-2-v2 (Level 3), obj-3-4 (Level 4)
#   opt steps : 0 = diffusion only, 8 = diffusion + 8 trajectory-optimization iterations
# Environment:
#   PRESTO_DIR : path to the official PRESTO clone (default: ../PRESTO next to this repo)
#   PYTHON     : python of the PRESTO environment (default: python3)
set -euo pipefail

LEVEL=${1:-obj-1-1}
NUM_EVAL=${2:-256}
OPT_STEP=${3:-0}
OPT=$([ "${OPT_STEP}" = 0 ] && echo 0 || echo 1)

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PRESTO_DIR="${PRESTO_DIR:-${HERE}/../PRESTO}"
PYTHON="${PYTHON:-python3}"
OUT_DIR="${HERE}/runs"

cd "${PRESTO_DIR}"
export PRESTO_CFG_PATH="${PWD}/presto/src/presto/cfg"   # importlib.resources cannot open a directory on Python 3.9.25
export PYTHONPATH="${PWD}/presto/scripts"
TAG="run-326-NEW2-O${OPT}-D1-P0-N${OPT_STEP}-${LEVEL}-S64-G0-C1"
mkdir -p "${OUT_DIR}"

"${PYTHON}" presto/scripts/evaluate.py train.batch_size=1 device=cuda show=none \
    load_dir=data/run-326 \
    pipeline.expand=4 \
    pipeline.cost.force_reset=0 pipeline.cost.relabel=0 pipeline.cost.sweep=1 pipeline.cost.margin=0.01 \
    data.shelf.dataset_dir="data/presto_cabinet_eval/${LEVEL}/merge-cloud-v2" \
    pipeline.use_cached=1 \
    data.shelf.prim=1 \
    pipeline.optimize=${OPT} pipeline.opt_margin=0.01 pipeline.n_opt_step=${OPT_STEP} \
    num_eval=${NUM_EVAL} shuffle=0 pipeline.apply_constraint=1 \
    skip_filtered=1 \
    pipeline.init_type=random pipeline.cond_type=data \
    pipeline.n_denoise_step=1 \
    pipeline.n_guide_step=0 pipeline.guide_start=256 \
    load_normalizer=ckpt diff_step=64 \
    eval_save_path="${OUT_DIR}/${TAG}.pkl" \
    2>&1 | tee "${OUT_DIR}/${TAG}.txt"
