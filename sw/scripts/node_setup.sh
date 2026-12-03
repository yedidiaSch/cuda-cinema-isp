#!/usr/bin/env bash
# Runs ON THE CLOUD NODE as root, once, during `pandion up` (--setup).
# Makes sure: NVIDIA driver works, CUDA compiler (nvcc), CMake and OpenCV are installed.
set -euo pipefail
WS="$(cd "$(dirname "$0")/.." && pwd)"
export DEBIAN_FRONTEND=noninteractive

echo ">> [setup] GPU driver"
if ! nvidia-smi; then
    echo "!! nvidia-smi failed: this node has no working NVIDIA driver."
    echo "!! (Lambda images normally ship it. Check the image / GPU type.)"
    exit 1
fi

# Pandion's firewall blocks outbound traffic once the node is up, so apt only works if the
# packages came in through `pandion up --packages` (see cloud.sh). Don't wait minutes on timeouts.
online() { timeout 5 bash -c '</dev/tcp/archive.ubuntu.com/80' 2>/dev/null; }

need=()
command -v cmake >/dev/null || need+=(cmake)
if ! command -v nvcc >/dev/null && [ ! -x /usr/local/cuda/bin/nvcc ]; then
    need+=(nvidia-cuda-toolkit)   # Ubuntu's toolkit; uses the driver already on the node
fi
if [ ${#need[@]} -gt 0 ]; then
    online || { echo "!! [setup] missing ${need[*]} and no network (Pandion firewall)"; exit 1; }
    echo ">> [setup] installing: ${need[*]}"
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "${need[@]}"
fi

# OpenCV is only for debayer (hello_gpu does not need it). Install just the 3 modules we use:
# the full libopencv-dev pulls in contrib/VTK/MPI etc., and on Lambda it hits "held packages" errors.
CV=(libopencv-core-dev libopencv-imgproc-dev libopencv-imgcodecs-dev)
if ! dpkg -s "${CV[@]}" >/dev/null 2>&1 && ! online; then
    echo "!! [setup] OpenCV missing and no network (Pandion firewall): add it to --packages in cloud.sh"
elif ! dpkg -s "${CV[@]}" >/dev/null 2>&1; then
    echo ">> [setup] installing OpenCV: ${CV[*]}"
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "${CV[@]}" \
        || echo "!! [setup] OpenCV install failed: hello_gpu will build, debayer will not"
fi

NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
echo ">> [setup] $("$NVCC" --version | tail -1)"
echo ">> [setup] cmake $(cmake --version | head -1 | awk '{print $3}')"
echo ">> [setup] opencv $(dpkg-query -W -f='${Version}' libopencv-core-dev 2>/dev/null || echo 'NOT installed')"

# The workload runs as an unprivileged user: make the workspace readable to everyone.
chmod -R a+rX "$WS"
echo ">> [setup] done"
