#!/usr/bin/env bash
# Download the M3AV v1.0 dataset (audio + slides/OCR/transcripts) from HuggingFace
# and extract it into <root>/data/raw/, so the experiments can run.
#
# Source: https://huggingface.co/datasets/CHHHH/M3AV_v1.0  (license: CC-BY-NC-SA-4.0)
# Size:   ~45 GB download (2 GB slides/OCR + ~43 GB audio, split into 9 parts).
#
# Usage:  bash scripts/download_data.sh [TARGET_ROOT]
#   TARGET_ROOT defaults to this package (making it self-contained). NOTHING from the
#   corpus ships with this package, neither the media nor the kaldi index nor the
#   transcripts, so this fetches all of it. The licence does not permit us to
#   redistribute any of it.
#
# Requires: huggingface_hub (in environment.yml), tar, ~90 GB free disk during extraction.
set -euo pipefail

REPO="CHHHH/M3AV_v1.0"
PKG="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${1:-${M3AV_ROOT:-$PKG}}"
DEST="$ROOT/data/raw"
DL="$ROOT/data/_m3av_download"
mkdir -p "$DEST" "$DL"

# pick the available HF CLI (new `hf` or legacy `huggingface-cli`)
if command -v hf >/dev/null 2>&1; then HF="hf download"
elif command -v huggingface-cli >/dev/null 2>&1; then HF="huggingface-cli download"
else echo "ERROR: install huggingface_hub (conda env create -f environment.yml)"; exit 1; fi

echo ">> Downloading $REPO into $DL (~45 GB; you may need 'huggingface-cli login' to accept the license)..."
# NOTE: the audio parts live under dataset_v1.0_onlyaudio_tar_gz/ in the repo, and each
# --include must carry a SINGLE pattern -- passing two patterns to one --include makes the
# CLI treat the second as a literal filename (downloads nothing / 404s).
$HF "$REPO" --repo-type dataset --local-dir "$DL" \
    --include "dataset_v1.0_noaudio.tar.gz" --include "dataset_v1.0_onlyaudio_tar_gz/*"

echo ">> Reassembling the split audio archive..."
cat "$DL"/dataset_v1.0_onlyaudio_tar_gz/dataset_v1.0_onlyaudio.tar.gz.* > "$DL/dataset_v1.0_onlyaudio.tar.gz"

echo ">> Extracting into $DEST ..."
tar -xzf "$DL/dataset_v1.0_noaudio.tar.gz"   -C "$DEST"
tar -xzf "$DL/dataset_v1.0_onlyaudio.tar.gz" -C "$DEST"

echo ">> Done."
echo "   $DEST/dataset_v1.0_onlyaudio/  (FLAC audio)"
echo "   $DEST/dataset_v1.0_noaudio/    (slides / OCR / transcripts)"
echo "   You can delete $DL to reclaim ~65 GB."
