#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
run_dir=${1:?Usage: run.sh NEW_RUN_DIRECTORY}
physical=${TILEOPS_PHYSICAL_DEVICE:-0}
guard=${MINP_NPU_GUARD:-/opt/tileops-env/bin/npu_guard.py}
source /opt/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE="$physical"
python "$guard" run --owner workspace/min-p-delivery --wait 1200 --timeout 2400 -- python "$own_dir/run.py" --run-dir "$run_dir"
