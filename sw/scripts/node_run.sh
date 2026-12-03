#!/usr/bin/env bash
# Runs ON THE CLOUD NODE: build for this exact GPU, then run a target.
#
#   node_run.sh hello                 build + run hello_gpu
#   node_run.sh debayer [args...]     build + run debayer on the sample clip (or your args)
#   node_run.sh cinema [args...]      build + run the cinema color path (LogC3 + look) on the sample clip
#   node_run.sh nr-demo               cinema on the sample clip with simulated high-ISO noise, NR off / low / medium
#   node_run.sh sanitize [tool] [prog] compute-sanitizer (memcheck | racecheck | ...) on debayer or cinema
#   node_run.sh build                 build only
#   node_run.sh <any command...>      build, then run that command (e.g. nsys profile ...)
#
# Build and output go to /tmp so it works for any user (the workspace may be read-only).
set -euo pipefail
WS="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${BUILD_DIR:-/tmp/gpu-lab-build}"
OUT="${OUT_DIR:-/tmp/gpu-lab-out}"
export PATH="/usr/local/cuda/bin:$PATH"

# Compile for exactly this GPU (e.g. A10 -> 86). Faster builds, no "no kernel image" errors.
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ARCH="${ARCH:-86}"

cmake -S "$WS/cpp" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" >/dev/null
cmake --build "$BUILD" -j"$(nproc)"
mkdir -p "$OUT"

target="${1:-hello}"
[ $# -gt 0 ] && shift
case "$target" in
    build)   echo ">> built for sm_$ARCH in $BUILD" ;;
    hello)   "$BUILD/hello_gpu" ;;
    debayer)
        if [ ! -x "$BUILD/debayer" ]; then
            echo "!! debayer was not built (OpenCV missing on this node: see setup output)"; exit 1
        fi
        if [ $# -eq 0 ]; then set -- "$WS/samples/crvd_scene1_iso1600" --out "$OUT"; fi
        "$BUILD/debayer" "$@"
        echo ">> fetch the images to your laptop with: scripts/cloud.sh fetch" ;;
    cinema)
        # CRVD scene 1 is exposed bright (to the right): -1.5 EV. Saturation 1.2 stands in for the
        # missing color matrix until a ColorChecker calibration.
        if [ $# -eq 0 ]; then
            set -- "$WS/samples/crvd_scene1_iso1600" --out "$OUT/cinema" --exposure -1.5 --sat 1.2
        fi
        "$BUILD/cinema" "$@"
        echo ">> fetch with: scripts/cloud.sh fetch   then: scripts/prores.sh cloud-out/gpu-lab-out/cinema" ;;
    nr-demo)
        # CRVD's frames are clean: add high-ISO-like noise (same model the NR is told about) and
        # record the same clip three times. Compare the ProRes files side by side.
        for nr in off low medium; do
            echo ">> NR $nr"
            "$BUILD/cinema" "$WS/samples/crvd_scene1_iso1600" --out "$OUT/nr_$nr" --exposure -1.5 --sat 1.2 \
                --add-noise 1 --noise-gain 3.2 --noise-read 6 --nr "$nr"
        done
        echo ">> fetch with: scripts/cloud.sh fetch   then: scripts/prores.sh cloud-out/gpu-lab-out/nr_low (etc.)" ;;
    sanitize)
        command -v compute-sanitizer >/dev/null || { echo "!! compute-sanitizer not found"; exit 1; }
        tool="${1:-memcheck}" prog="${2:-debayer}"
        if [ "$prog" = cinema ]; then   # 3 frames: the NR's first frame, then two with history
            args=("$WS/samples/crvd_scene1_iso1600" --out /tmp/gpu-lab-sanitize --frames 3 --nr low)
        else
            args=("$WS/samples/crvd_scene1_iso1600" --out /tmp/gpu-lab-sanitize --frames 2 --repeat 1)
        fi
        compute-sanitizer --tool "$tool" --error-exitcode 9 "$BUILD/$prog" "${args[@]}" ;;
    *)       cd "$BUILD" && "$target" "$@" ;;
esac
