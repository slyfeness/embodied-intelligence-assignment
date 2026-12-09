#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD"
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a results/v6_schedule.log; }
cpu() {
   sbatch --wait -p gre -A professors -N1 -n1 -c6 --mem=18G -t 00:55:00 \
     -o "logs/v6-$1-%j.log" cache/run_cpu.sh "$1"
}
gpu() { bash tools/v3_launch.sh 214928 tools.v6_jobs "$@"; }
passed() { env/bin/python -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["passed"])' "$1"; }
stage="$1"
if [[ "$stage" == smoke ]]; then
    say "V6 native integrated smoke: D2 and B1-P."
    gpu smoke
    say "V6 integrated smoke finished. Waiting for acceptance of state isolation and sampler evidence."
    exit
fi
if [[ "$stage" == dev ]]; then
    say "V6 starting five paired developer arms × two seeds."
    gpu dev
    cpu gate
    if ! passed results/v6_mechanism_gate.json; then
        say "V6 development mechanism or safety gate not met. Formal work remains gated."
        exit
    fi
    say "V6 development gate passed."
fi
if [[ "$stage" == formal || "$stage" == dev ]]; then
    passed results/v6_mechanism_gate.json
    say "V6 training six independent BASE policies."
    gpu base
    cpu base-gate
    if ! passed results/v6_base_gate.json; then
        say "V6 fewer than four eligible seeds. Stop formal comparisons."
        exit
    fi
    for wave in 1 2 3 4 5; do
        say "V6 formal wave $wave."
        gpu formal --limit 8 --batch "wave$wave"
    done
    cpu terminal
    count=$(env/bin/python -c 'import json; print(json.load(open("results/v6_formal_terminal.json"))["evaluable_models"])')
    rough=$(sbatch --parsable --array="0-$((count-1))%8" -p gre -A professors -N1 -n1 -c8 --mem=24G -t 01:15:00 \
      -o 'logs/v6-rough-%A_%a.log' cache/run_cpu.sh rough)
    say "CPU rough-terrain evaluations $rough for $count final models."
    gpu test
    cpu dose
    say "V6 formal GPU evaluation and exposure audit finished. CPU rough array: $rough."
fi
