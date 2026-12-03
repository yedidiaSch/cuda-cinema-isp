#!/usr/bin/env bash
# Download the sample clip (CRVD scene 1, ISO 1600: 7 raw frames) into samples/.
# The dataset is not in this repo: CC BY-NC-SA 4.0, academic use only.
# See https://github.com/cao-cong/RViDeNet
#
#   scripts/get_samples.sh [dest]      needs: pip install gdown, unzip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/samples/crvd_scene1_iso1600}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python3 -c "import gdown" 2>/dev/null || { echo "gdown not found: pip install gdown" >&2; exit 1; }
python3 -m gdown 1dSC748iD8O8G7JHQH0-Kap19sP8uRE05 -O "$TMP/scene1.zip"
mkdir -p "$DEST"
unzip -joq "$TMP/scene1.zip" '*/ISO1600/*.tiff' -d "$DEST"
echo ">> $(ls "$DEST" | wc -l) frames in $DEST"
