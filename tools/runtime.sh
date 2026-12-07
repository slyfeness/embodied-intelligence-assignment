
export GO1_PROJECT="${GO1_PROJECT:-/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v2-20261207}"
export PYTHONPATH="$(dirname "$(realpath "$GO1_PROJECT/go1study")"):$GO1_PROJECT/vendor/mujoco_playground"
export PATH="$GO1_PROJECT/env/bin:$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$GO1_PROJECT/cache/jax"
export WARP_CACHE_PATH="$GO1_PROJECT/cache/warp"
export XDG_CACHE_HOME="$GO1_PROJECT/cache/xdg"
export TMPDIR="$GO1_PROJECT/cache/tmp"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' no_proxy='*'
PY="$GO1_PROJECT/env/bin/python"

B=/file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007/lib/python3.11/site-packages
nvlib=""
for dir in "$B"/nvidia/*/lib; do if test -d "$dir"; then nvlib="${nvlib:+$nvlib:}$dir"; fi; done
export LD_LIBRARY_PATH="$nvlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc="$GO1_PROJECT/env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
if test -x "$nvcc/bin/ptxas"; then
    export PATH="$nvcc/bin:$PATH"
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$nvcc"
fi

ulimit -c 0
