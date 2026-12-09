#!/bin/bash
# Run from the independent project root, either on a Slurm worker or CPU batch.
root="$(pwd -P)"
runtime="${GO1_RUNTIME:-/file_storage01/home/weiyu/lanyi/envs/go1-course-runtime-20261209}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root:$root/vendor/playground"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$runtime/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export MUJOCO_GL=egl
export JAX_COMPILATION_CACHE_DIR="$root/cache/jax"
export WARP_CACHE_PATH="$root/cache/warp/gpu-${CUDA_VISIBLE_DEVICES:-cpu}"
export XDG_CACHE_HOME="$root/cache/xdg"
export MPLCONFIGDIR="$root/cache/xdg/matplotlib"
export TMPDIR="$root/cache/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY='*' no_proxy='*'
ld=""
for p in "$runtime"/lib/python3.11/site-packages/nvidia/*/lib /file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007/lib/python3.11/site-packages/nvidia/*/lib; do
    if test -d "$p"; then ld="${ld:+$ld:}$p"; fi
done
export LD_LIBRARY_PATH="$ld${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$runtime/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$runtime/bin:$PATH"
mkdir -p "$JAX_COMPILATION_CACHE_DIR" "$WARP_CACHE_PATH" "$TMPDIR" "$MPLCONFIGDIR"
GRID_PY="$runtime/bin/python"
