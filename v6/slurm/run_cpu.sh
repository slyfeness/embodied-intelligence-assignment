#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu MUJOCO_GL=disable CUDA_VISIBLE_DEVICES=""
source tools/runtime.sh
action="$1"
shift
case "$action" in
  gate) "$PY" -m tools.v6_gate dev ;;
  dose) "$PY" -m tools.v6_gate formal ;;
  rough) "$PY" -m tools.v6_jobs rough ;;
  base-gate|terminal) "$PY" -m tools.v6_plan "$action" ;;
  report)
    if test -d /file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa/usr/lib/x86_64-linux-gnu; then
      export LD_LIBRARY_PATH="/file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
    fi
    export MUJOCO_GL=osmesa
    "$PY" -m tools.v6_report ;;
  *) exit 2 ;;
esac
