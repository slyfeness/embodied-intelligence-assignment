#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu MUJOCO_GL=disable CUDA_VISIBLE_DEVICES=""
source tools/runtime.sh
"$PY" -m tools.v6_plan "$@"
