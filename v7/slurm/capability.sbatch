#!/bin/bash
#SBATCH -J go1v7-m1
#SBATCH -p gre
#SBATCH -A professors
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH -t 00:30:00
set -euo pipefail
V=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v7-20261209
O=$V/../v6-20261209
cd "$V"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
"$O/env/bin/python" source/v7_capability.py "$O/release_work/repo/v6" results/capability_audit --checkpoint-root "$O/logs"
