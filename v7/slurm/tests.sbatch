#!/bin/bash
#SBATCH -J go1v7-tests
#SBATCH -p gre
#SBATCH -A professors
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH -t 00:12:00
set -euo pipefail
export GO1_PROJECT=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v7-20261209
cd "$GO1_PROJECT"
source tools/runtime.sh
"$PY" repo/tests/test_v7.py
