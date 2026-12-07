#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' no_proxy='*'
sha=124a73fa3303f75a62f8fe04d329b829ed0ebdfb
if [ ! -f vendor/mujoco_playground/pyproject.toml ]; then
    if GIT_TERMINAL_PROMPT=0 timeout 8 git -c credential.helper= -c http.proxy= ls-remote https://gitee.com/mirrors/mujoco_playground.git refs/tags/v0.2.0 | grep -q "$sha"; then
        url="https://gitee.com/mirrors/mujoco_playground/repository/archive/$sha.tar.gz"
    else
        url="https://codeload.github.com/google-deepmind/mujoco_playground/tar.gz/$sha"
    fi
    curl --noproxy '*' --proto '=https' --proto-redir '=https' -fsSL --connect-timeout 8 --max-time 180 --retry 2 \
        -w 'HTTP=%{http_code} ip=%{remote_ip} bytes=%{size_download} seconds=%{time_total} Bps=%{speed_download}\n'         "$url" -o cache/playground-v0.2.0.tgz.part
    mv cache/playground-v0.2.0.tgz.part cache/playground-v0.2.0.tgz
    mkdir -p vendor/mujoco_playground
    tar -xzf cache/playground-v0.2.0.tgz -C vendor/mujoco_playground --strip-components=1
fi
test -s vendor/mujoco_playground/LICENSE
sha256sum cache/playground-v0.2.0.tgz > results/source_archive.sha256
printf '%s\n' "$sha" > results/source_revision.txt
touch results/SOURCE_OK
