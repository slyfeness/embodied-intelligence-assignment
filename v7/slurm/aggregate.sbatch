#!/bin/bash
#SBATCH -J go1v7-sum
#SBATCH -p gre
#SBATCH -A professors
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:20:00
set -euo pipefail
export GO1_PROJECT=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v7-20261209
cd "$GO1_PROJECT"
source tools/runtime.sh
"$PY" -m tools.v7_aggregate "$@"
