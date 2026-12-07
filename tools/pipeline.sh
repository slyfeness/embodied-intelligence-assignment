#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
MESA=/file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa/usr/lib/x86_64-linux-gnu
cd "$F"
source tools/runtime.sh
test -f results/SMOKE_OK
IFS=',' read -r -a devices <<<"$CUDA_VISIBLE_DEVICES"
"$PY" -m tools.grid --phase probe
"$PY" -m tools.grid --phase train
if [ ! -f configs/eval_manifest.json ]; then
    pids=()
    for i in 0 1; do
        scenes=(S2 S3)
        scene="${scenes[$i]}"
        if test -s "results/calibration/${scene}_selection.json"; then continue; fi
        CUDA_VISIBLE_DEVICES="${devices[$i]}" "$PY" -m eval.calibrate --scene "$scene" > "logs/calibration_$scene.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for p in "${pids[@]}"; do wait "$p" || status=1; done
    if [ "$status" -ne 0 ]; then exit "$status"; fi
    if grep -Ei -m 1 'overflow|opt.ccd_iterations' logs/calibration_S3.log; then
        echo 'Rough terrain calibration has contact diagnostics; review before freezing'
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -m eval.calibrate --freeze
fi
"$PY" -m tools.grid --phase eval
"$PY" -m tools.aggregate
"$PY" -m tools.plots
backend=$("$PY" -c 'import json; print(json.load(open("results/render_probe.json"))["backend"])')
export MUJOCO_EGL_DEVICE_ID="${devices[0]}"
if [ "$backend" = egl ]; then
    if ! CUDA_VISIBLE_DEVICES="${devices[0]}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$MESA" MUJOCO_GL=egl \
        "$PY" -m tools.render_traces > logs/render_traces_egl.log 2>&1; then
        backend=osmesa
    fi
fi
if [ "$backend" = osmesa ]; then
    CUDA_VISIBLE_DEVICES="${devices[0]}" LD_LIBRARY_PATH="$MESA:${LD_LIBRARY_PATH:-}" MUJOCO_GL=osmesa \
        "$PY" -m tools.render_traces > logs/render_traces_osmesa.log 2>&1
fi
"$PY" -m tools.export
CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -m eval.verify_minimal --group B2 --seed 101 --scene S2
"$PY" -m tools.report

