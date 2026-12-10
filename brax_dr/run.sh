#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
root=brax_dr/data
mkdir -p brax_dr/logs
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
test "${#devices[@]}" -eq 4

train_seed() {
    "$GRID_PY" -m brax_dr.train_native train --seed "$1" --root "$root" >"brax_dr/logs/train_$1.log" 2>&1
}

assay_seed() {
    local seed=$1
    local phases=(25 50 75 100)
    local pids=()
    local status=0
    for i in 0 1 2 3; do
        local phase="${phases[$i]}"
        CUDA_VISIBLE_DEVICES="${devices[$i]}" "$GRID_PY" -m brax_dr.assay "$seed" "$phase" "$root" \
          >"brax_dr/logs/assay_${seed}_p${phase}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}

case "$1" in
    smoke)
        "$GRID_PY" -m brax_dr.train_native smoke --root "$root"
        ;;
    development)
        train_seed 9001
        assay_seed 9001
        "$GRID_PY" -m brax_dr.gate --development
        ;;
    formal)
        for seed in 101 202 303; do
            train_seed "$seed"
            assay_seed "$seed"
        done
        ;;
    train)
        train_seed "$2"
        ;;
    assay)
        assay_seed "$2"
        ;;
    *)
        echo 'Usage: run.sh smoke | development | formal | train SEED | assay SEED' >&2
        exit 2
        ;;
esac
