#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu MUJOCO_GL=disable
source tools/runtime.sh
"$PY" -m unittest discover -s tests "$@"
