#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
source tools/runtime.sh
"$PY" -m tools.validate_training --smoke
