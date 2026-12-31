#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
source "$own_dir/../env.sh"
run_dir=${1:-"/workspace/results/conv2d-newrepo-results/$(date +%Y%m%d_%H%M%S)"}
if [ "$#" -gt 0 ]; then shift; fi
python /opt/tileops-env/bin/npu_guard.py run --owner workspace/conv2d-perf --wait 600 --timeout 3600 -- python "$own_dir/run.py" --run-dir "$run_dir" "$@"
cp "$run_dir/result.json" "$own_dir/result.json"
