#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v2-20261207
cd "$F"
source tools/runtime.sh
"$PY" -m "$@"
