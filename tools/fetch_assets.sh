#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
B=/file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007
cd "$F"
test -f results/SOURCE_OK
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' no_proxy='*'
"$B/bin/python" tools/fetch_go1_assets.py
