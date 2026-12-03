#!/usr/bin/env bash
# Cloud GPU workflow through Pandion (Lambda is Pandion's GPU provider).
#
#   scripts/cloud.sh login           one time: store the Lambda API key (pandion login)
#   scripts/cloud.sh prices          GPU types + hourly price
#   scripts/cloud.sh plan            dry run: what `up` would create and cost - creates NOTHING
#   scripts/cloud.sh up              create the GPU node, upload the project, setup, run hello_gpu
#   scripts/cloud.sh setup           re-run node setup (nvcc, cmake, OpenCV) on a running node
#   scripts/cloud.sh dev [target]    upload your changed code + build + run (default target: debayer)
#   scripts/cloud.sh run <target>    build + run without uploading (hello | debayer | build | any cmd)
#   scripts/cloud.sh fetch           download the output images to ./cloud-out/
#   scripts/cloud.sh ssh             shell on the node (nsys, ncu, compute-sanitizer, nvidia-smi)
#   scripts/cloud.sh status          running clusters + cost so far
#   scripts/cloud.sh down            DESTROY the node - billing stops only after this!
#
# Settings (env vars):  PROVIDER=lambda|runpod  GPU=a10 (runpod: a4000)  ID=gpu-lab  MAX_COST=5
#                       TTL=30m (lambda only)  REGION=us-west-1 (runpod: e.g. EU-RO-1)
#                       PANDION=~/git/pandion/bin/pandion   (a dev build instead of the installed one)
# Runpod needs Pandion's RunPod provider (PR #128) and RUNPOD_API_KEY in .env.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROVIDER="${PROVIDER:-lambda}"
case "$PROVIDER" in
    lambda) GPU="${GPU:-a10}" ;;
    runpod) GPU="${GPU:-a4000}" ;;
    *) echo "PROVIDER must be lambda or runpod" >&2; exit 2 ;;
esac
ID="${ID:-gpu-lab}"
MAX_COST="${MAX_COST:-5}"
TTL="${TTL:-30m}"
REGION="${REGION:-}"                 # empty = provider's choice
PANDION="${PANDION:-pandion}"
REMOTE=/srv/gpu-lab

# API keys from .env (kept out of the node sync by .gitignore).
# Pandion reads LAMBDA_API_KEY / RUNPOD_API_KEY.
# .env sits at the top of the camera project (one level above sw/), or in sw/.
for envf in "$ROOT/../.env" "$ROOT/.env"; do
    if [ -f "$envf" ]; then set -a; . "$envf"; set +a; fi
done
export LAMBDA_API_KEY="${LAMBDA_API_KEY:-${LAMBDA_KEY:-}}"
export RUNPOD_API_KEY="${RUNPOD_API_KEY:-${RUNPOD_KEY:-}}"

# Pandion only creates the node. We upload + set up ourselves: Pandion 0.7.2 runs --setup before
# syncing --workspace, so a setup script inside the workspace fails.
# Apt packages go through --packages: Pandion installs them before its firewall blocks all
# outbound traffic (apt inside node_setup.sh can't reach the Ubuntu mirrors afterwards).
# Runpod pods have no idle power-off (--ttl): they bill until `down`. Boots include an image pull
# plus apt, so allow more time there.
up_args=(--provider "$PROVIDER" --gpu "$GPU" --id "$ID"
         --packages libopencv-core-dev,libopencv-imgproc-dev,libopencv-imgcodecs-dev
         --max-cost "$MAX_COST" ${REGION:+--region "$REGION"})
if [ "$PROVIDER" = lambda ]; then up_args+=(--ttl "$TTL"); else up_args+=(--provision-timeout 25m); fi

# Run a command on the node as the login user (sudo only if that user is not root).
on_node() { "$PANDION" ssh --id "$ID" -- "$@"; }

# upload [dirs...]   default: the code only (cpp scripts). `up` also sends the sample frames.
upload() {
    local dirs=(cpp scripts); [ $# -eq 0 ] || dirs=("$@")
    echo ">> uploading ${dirs[*]} to the node"
    tar -C "$ROOT" -czf - "${dirs[@]}" | on_node \
        "S=; [ \"\$(id -u)\" = 0 ] || S=sudo; \$S mkdir -p $REMOTE && \$S tar -xzf - -C $REMOTE && \$S chmod -R a+rX $REMOTE"
}
setup() { on_node "S=; [ \"\$(id -u)\" = 0 ] || S=sudo; \$S bash $REMOTE/scripts/node_setup.sh"; }

case "${1:-help}" in
    login)  "$PANDION" login --provider "$PROVIDER" ;;
    prices) "$PANDION" list-gpus --provider "$PROVIDER" ;;
    plan)   "$PANDION" up "${up_args[@]}" --dry-run -- true ;;
    up)
        echo ">> creating $GPU node '$ID' on $PROVIDER (max cost $MAX_COST)"
        echo ">> REMEMBER: scripts/cloud.sh down when you finish - power-off does NOT stop billing"
        "$PANDION" up "${up_args[@]}" --no-run -- true
        upload cpp scripts samples
        setup
        on_node bash "$REMOTE/scripts/node_run.sh" hello ;;
    setup)  setup ;;
    dev)    shift; upload; on_node bash "$REMOTE/scripts/node_run.sh" "${@:-debayer}" ;;
    run)    shift; on_node bash "$REMOTE/scripts/node_run.sh" "$@" ;;
    fetch)
        mkdir -p "$ROOT/cloud-out"
        on_node "tar -C /tmp -czf - gpu-lab-out" | tar -C "$ROOT/cloud-out" -xzf -
        echo ">> images in cloud-out/gpu-lab-out/" ;;
    ssh)    "$PANDION" ssh --id "$ID" ;;
    status) "$PANDION" ls --provider "$PROVIDER" ;;
    down)   "$PANDION" down --provider "$PROVIDER" --id "$ID" ;;
    *)      sed -n '2,19p' "$0" ;;
esac
