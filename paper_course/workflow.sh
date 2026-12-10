#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
ROOT=paper_course
cfg="$ROOT/configs/frozen.json"
base="${GO1_BASELINE_ROOT:-/file_storage01/home/weiyu/lanyi/projects/go1_native_brax_domain_randomization/brax_dr/data}"
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
test "${#cards[@]}" -eq 4

train() {
  "$GRID_PY" -m paper_course.train "$1" "$2" "$3" >"$ROOT/logs/${3}_${1}_${2}.log" 2>&1
}

eval_phase() {
  local io=$1
  local phase=$2
  local path="$ROOT/data/formal/$io/checkpoints/p$phase.params"
  local flags=()
  local scenarios=(expanded fundamental)
  if [[ "$phase" == 100 ]]; then
    scenarios+=(slope push push_control noise0 noise1 noise2)
    flags+=(--render)
  fi
  "$GRID_PY" -m paper_course.evaluate "$path" "$ROOT/data/assays/${io}_p$phase" \
    --config "$cfg" "${flags[@]}" --scenarios "${scenarios[@]}"
  if [[ "$phase" == 100 ]]; then
    "$GRID_PY" -m paper_course.export_policy "$path" "$ROOT/data/exports/$io"
  fi
}

case "$1" in
  train-all)
    for stage in smoke development formal; do bash "$0" "$stage"; done
    ;;
  evaluate-all)
    for stage in assays reference-assays; do bash "$0" "$stage"; done
    ;;
  smoke)
    "$GRID_PY" -m paper_course.tests.test_curriculum >"$ROOT/logs/course_tests.log" 2>&1
    cp "$ROOT/logs/course_tests.log" "$ROOT/data/course_tests_passed"
    for group in A B G G-R; do train "$group" 9001 smoke; done
    ;;
  development)
    for group in A B G G-R; do test -s "$ROOT/data/smoke/${group}_9001/TRAINING_COMPLETE.json"; done
    "$GRID_PY" -m paper_course.tests.test_curriculum >"$ROOT/logs/course_4gpu_test.log" 2>&1
    train G 9001 development
    weight="$ROOT/data/development/G_9001/checkpoints/p100.params"
    CUDA_VISIBLE_DEVICES="${cards[0]}" "$GRID_PY" -m paper_course.evaluate "$weight" "$ROOT/data/assays/G_9001_p100" \
       --config "$cfg" --scenarios expanded fundamental >"$ROOT/logs/G_9001_assay.log" 2>&1 &
    p1=$!
    CUDA_VISIBLE_DEVICES="${cards[1]}" "$GRID_PY" -m paper_course.export_policy "$weight" "$ROOT/data/exports/G_9001" \
       >"$ROOT/logs/G_9001_export.log" 2>&1 &
    p2=$!
    status=0
    for pid in "$p1" "$p2"; do wait "$pid" || status=1; done
    if ((status!=0)); then exit "$status"; fi
    "$GRID_PY" -m paper_course.development_gate
    ;;
  formal)
    # Paired by training seed, sequential and four-device for every optimizer run.
    for seed in 101 202 303; do
      for group in A B G G-R; do
        train "$group" "$seed" formal
      done
    done
    ;;
  assays)
    pids=()
    groups=(A B G G-R)
    for i in 0 1 2 3; do
      group=${groups[$i]}
      (
        export CUDA_VISIBLE_DEVICES="${cards[$i]}"
        for seed in 101 202 303; do for phase in 25 50 75 100; do
          eval_phase "${group}_$seed" "$phase" >"$ROOT/logs/assay_${group}_${seed}_p$phase.log" 2>&1
        done; done
      ) &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status"
    ;;
  reference-assays)
    pids=()
    for i in 0 1 2; do
      seeds=(101 202 303)
      seed=${seeds[$i]}
      (
        export CUDA_VISIBLE_DEVICES="${cards[$i]}"
        weight="$base/seed_$seed/checkpoints/p100.params"
        if [[ ! -s "$weight" ]]; then weight="$ROOT/data/reference_weights/BASE_${seed}_p100.params"; fi
        "$GRID_PY" -m paper_course.evaluate "$weight" "$ROOT/data/reference_extras_$seed" \
          --config "$cfg" --scenarios expanded fundamental slope push push_control noise0 noise1 noise2 --render
        "$GRID_PY" -m paper_course.export_policy "$weight" "$ROOT/data/exports/BASE_$seed"
      ) >"$ROOT/logs/base_$seed.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status"
    ;;
  *) exit 2 ;;
esac
