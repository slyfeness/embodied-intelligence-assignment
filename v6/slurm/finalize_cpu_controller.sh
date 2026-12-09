#!/bin/bash
set -euo pipefail
pid=$(cat cache/formal_controller.pid)
while :; do
    line=$(grep 'formal GPU evaluation and exposure audit finished' results/v6_schedule.log | tail -1 || true)
    if test -n "$line"; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then
        sleep 15
        line=$(grep 'formal GPU evaluation and exposure audit finished' results/v6_schedule.log | tail -1 || true)
        if test -n "$line"; then break; fi
        echo "Formal controller ended before evaluation/exposure completion."
        exit 1
    fi
    sleep 15
done
rough=$(grep -oE '[0-9]+\.$' <<< "$line" | tr -d .)
test -n "$rough"
report=$(sbatch --parsable --dependency=afterok:"$rough" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:10:00 \
    -o 'logs/v6-final-report-%j.log' cache/run_cpu.sh report)
pack=$(sbatch --parsable --dependency=afterok:"$report" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:45:00 \
    -o 'release_work/prepare-%j.log' release_work/prepare.sh)
printf 'rough=%s\nreport=%s\nprepare=%s\n' "$rough" "$report" "$pack" | tee release_work/jobs.txt
