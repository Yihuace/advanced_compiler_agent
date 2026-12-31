#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
source /opt/tileops-env/activate.sh
python /opt/tileops-env/bin/npu_guard.py run --owner workspace/nsa-precision --wait 600 --timeout 900 -- python "$own_dir/run.py" --output "${1:-$own_dir/result.json}" "${@:2}"
