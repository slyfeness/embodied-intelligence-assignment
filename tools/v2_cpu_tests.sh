#!/bin/bash
set -euo pipefail
source tools/runtime.sh
"$PY" "$(dirname "$(realpath "$GO1_PROJECT/go1study")")/tests/test_v2.py"
