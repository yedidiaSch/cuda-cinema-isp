#!/usr/bin/env bash
# Compile everything locally inside the CUDA Docker image (no GPU or sudo needed).
# Catches compile errors before you pay for a cloud GPU.
#
#   scripts/build.sh            configure + build into build/docker/
#   scripts/build.sh clean      wipe the build dir first
#   scripts/build.sh shell      interactive shell in the build container
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=gpu-lab-dev
BUILD=build/docker

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo ">> building docker image $IMAGE (first time only, a few minutes)"
    MIRROR=$(grep -hoE 'http://[a-z]+\.archive\.ubuntu\.com/ubuntu/' /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list 2>/dev/null | head -1 || true)
    docker build -t "$IMAGE" ${MIRROR:+--build-arg UBUNTU_MIRROR=$MIRROR} "$ROOT/docker"
fi

run() { docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT:/work" -w /work "$IMAGE" "$@"; }

case "${1:-}" in
    shell) docker run --rm -it -u "$(id -u):$(id -g)" -v "$ROOT:/work" -w /work "$IMAGE" bash; exit ;;
    clean) rm -rf "$ROOT/$BUILD" ;;
esac

run bash -c "cmake -S cpp -B $BUILD -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build $BUILD -j\$(nproc)"
echo ">> OK: binaries in $BUILD/ (hello_gpu, debayer). Run them on a GPU: scripts/cloud.sh"
