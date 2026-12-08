#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu MUJOCO_GL=disable CUDA_VISIBLE_DEVICES=""
source tools/runtime.sh
case "$1" in
  m2)
    "$PY" -m tools.v5_calibration_summary
    if "$PY" -c 'from go1study.project import load_json; raise SystemExit(not load_json("configs/v5_course_locked.json")["passed"])'; then
        "$PY" -m tools.v5_gates dev-plan
    fi
    ;;
  dev-gate|base-gate|formal-plan|terminal|formal-dose|seeds)
    "$PY" -m tools.v5_gates "$1"
    ;;
  rough)
    "$PY" -m tools.v5_jobs rough
    ;;
  report)
    "$PY" -m tools.v5_report
    if test -s results/v5_mechanism_gate.json; then
        mesa=/file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa/usr/lib/x86_64-linux-gnu
        MUJOCO_GL=osmesa LD_LIBRARY_PATH="$mesa:$LD_LIBRARY_PATH" "$PY" -m tools.v5_report --frames
    fi
    "$PY" -m unittest discover -s tests -v
    ;;
esac
