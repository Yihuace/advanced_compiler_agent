#!/usr/bin/env bash
# perf17 L2 cache hint measurement environment.
source /workspace/advanced_compiler_agent/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd17
export TILEOPS_TASK_DIR=/workspace/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17
export PYTHONPATH=/workspace/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/TileOPs:${PYTHONPATH:-}
cd /workspace/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt
