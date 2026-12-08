#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD"
resident=214928
note=results/v5_schedule.log
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$note"; }
success() { env/bin/python -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["passed"])' "$1"; }
cpu() {
    sbatch --wait -p gre -A professors -N1 -n1 -c6 --mem=18G -t 00:40:00 \
        -o "logs/v5-$1-%j.log" cache/v5_cpu_stage.sh "$1"
}
gpu() { bash tools/v3_launch.sh "$resident" tools.v5_jobs "$@"; }
if test "${1:-}" != "--from-m2"; then
    cal=logs/queues/V5-calibration/receipt.json
    while ! test -s "$cal"; do sleep 12; done
    env/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); assert len(p["done"])==4 and not p["failures"]' "$cal"
fi
say "All four calibration workers completed. M2 freezes the course from development evidence."
cpu m2
if ! success configs/v5_course_locked.json; then
    say "M2 challenge gate not met; publish calibration-only evidence."
    cpu report
    exit
fi
say "M2 passed. Starting the six M3 development branches."
gpu dev
cpu dev-gate
if ! success results/v5_mechanism_gate.json; then
    say "M3 mechanism gate not met; publish measured development evidence."
    cpu report
    exit
fi
say "M3 passed. Starting six independent formal bases."
cpu seeds
gpu base
cpu base-gate
if ! success results/v5_base_gate.json; then
    say "M4 base qualification below independent-seed threshold."
    cpu report
    exit
fi
cpu formal-plan
for wave in 1 2 3; do
    say "Starting formal continuation wave $wave."
    gpu formal --limit 8 --batch "wave$wave"
done
cpu terminal
count=$(env/bin/python -c 'import json;print(json.load(open("results/v5_formal_terminal.json"))["evaluable_models"])')
rough=$(sbatch --parsable --array="0-$((count-1))%8" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:15:00 \
    -o 'logs/v5-rough-%A_%a.log' cache/v5_cpu_stage.sh rough)
say "Started CPU rough evaluations $rough for $count models."
gpu test
cpu formal-dose
report=$(sbatch --parsable --dependency=afterok:"$rough" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:00:00 \
    -o 'logs/v5-report-%j.log' cache/v5_cpu_stage.sh report)
say "Final report job $report after rough $rough."
