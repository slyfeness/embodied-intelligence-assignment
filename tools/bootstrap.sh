#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
B=/file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007
cd "$F"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' no_proxy='*'
export PIP_CACHE_DIR="$F/cache/pip" TMPDIR="$F/cache/tmp" XDG_CACHE_HOME="$F/cache/xdg"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
if [ ! -x env/bin/python ]; then "$B/bin/python" -m venv env; fi
printf '%s\n' "$B/lib/python3.11/site-packages" > env/lib/python3.11/site-packages/reuse_zhurong_torch.pth
PY="$F/env/bin/python"
"$PY" -m pip --disable-pip-version-check --isolated install --cache-dir "$PIP_CACHE_DIR" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ -r configs/requirements.txt
source tools/runtime.sh
"$PY" -c 'from importlib.metadata import version; import torch, jax, mujoco; print(jax.__version__, mujoco.__version__, torch.__version__, version("rsl-rl-lib")); assert jax.__version__=="0.6.2"; assert mujoco.__version__=="3.6.0"'
"$PY" -m pip freeze > results/environment_freeze.txt
touch results/DEPS_OK
