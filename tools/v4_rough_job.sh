#!/bin/bash
set -euo pipefail
# The rough evaluation consumes CPU trajectories only and never renders.
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable
source tools/runtime.sh
exec "$PY" -m tools.v4_formal test --scenario rough
