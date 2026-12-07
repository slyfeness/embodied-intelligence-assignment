#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
P=/file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa
cd "$F"
source tools/runtime.sh
test -e results/DEPS_OK
test -e results/ASSETS_OK
IFS=',' read -r -a devices <<<"$CUDA_VISIBLE_DEVICES"
if [ "${#devices[@]}" != 4 ]; then echo 'Expected four assigned GPUs'; exit 1; fi
printf '%s\n' "${devices[@]}" > results/allocated_gpu_ids.txt
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv > logs/gpu_preflight.csv
export MUJOCO_EGL_DEVICE_ID="${devices[0]}"
MESA="$P/usr/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu"
if [ ! -s results/render_probe.json ]; then
    if ! CUDA_VISIBLE_DEVICES="${devices[0]}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$MESA" MUJOCO_GL=egl \
             "$PY" -m tools.render_probe --smoke > logs/render_egl.log 2>&1; then
        CUDA_VISIBLE_DEVICES="${devices[0]}" LD_LIBRARY_PATH="$MESA:${LD_LIBRARY_PATH:-}" MUJOCO_GL=osmesa \
             "$PY" -m tools.render_probe --smoke > logs/render_osmesa.log 2>&1
    fi
fi
CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -m tools.source_audit --smoke > logs/source_audit.log 2>&1
"$PY" -m tools.smoke_logic >> logs/source_audit.log 2>&1
if [ ! -f logs/smoke/B0/9001/receipt.json ]; then
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -m go1study.training --group B0 --seed 9001 --smoke > logs/B0-smoke.log 2>&1
fi
for i in 1 2 3; do
    mode="B$i"
    if [ -f "logs/smoke/$mode/9001/receipt.json" ]; then continue; fi
    CUDA_VISIBLE_DEVICES="${devices[$i]}" "$PY" -m go1study.training --group "$mode" --seed 9001 --smoke > "logs/$mode-smoke.log" 2>&1 &
    pids[$i]=$!
done
status=0
for pid in "${pids[@]-}"; do
    if [ -n "$pid" ]; then wait "$pid" || status=1; fi
done
if [ "$status" -ne 0 ]; then echo "Training smoke failure; inspect per-group log" >&2; exit "$status"; fi
if [ ! -f results/eval_smoke/B0_9001_S2.json ]; then
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -m eval.evaluate --group B0 --seed 9001 --smoke --scene S2 --horizon 425 > logs/smoke_eval.log 2>&1
fi
if [ ! -f figures/go1_smoke_replay.png ]; then
    backend=$("$PY" -c 'import json; print(json.load(open("results/render_probe.json"))["backend"])')
    CUDA_VISIBLE_DEVICES="${devices[0]}" LD_LIBRARY_PATH="$MESA:${LD_LIBRARY_PATH:-}" MUJOCO_GL="$backend" "$PY" -m tools.render_traces --smoke > logs/smoke_replay.log 2>&1
fi
touch results/SMOKE_OK

