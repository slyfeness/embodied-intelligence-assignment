#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD"
test -s results/v6_formal_terminal.json
test ! -s results/v6_formal_sampling_behavior.json
if test -e logs/queues/V6-test-all/events.jsonl; then
    echo "GPU evaluation was already scheduled; inspect its actual ledger first."
    exit 2
fi
count=$(env/bin/python -c 'import json; d=json.load(open("results/v6_formal_terminal.json")); print(d["evaluable_models"])')
rough=$(sbatch --parsable --array="0-$((count-1))%8" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:15:00 -o 'logs/v6-rough-%A_%a.log' cache/run_cpu.sh rough)
{
    printf '%s CPU rough-terrain evaluations %s for %s final models.\n' "$(date -u +%FT%TZ)" "$rough" "$count"
} | tee -a results/v6_schedule.log
bash tools/v3_launch.sh 214928 tools.v6_jobs test
sbatch --wait -p gre -A professors -N1 -n1 -c6 --mem=18G -t 00:55:00 -o 'logs/v6-dose-%j.log' cache/run_cpu.sh dose
printf '%s V6 formal GPU evaluation and exposure audit finished. CPU rough array: %s.\n' "$(date -u +%FT%TZ)" "$rough" | tee -a results/v6_schedule.log
