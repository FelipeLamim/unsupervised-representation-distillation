#!/usr/bin/env bash
# Explicit input acquisition (the only step that uses the internet).
# Downloads the official STL-10 binary tarball and the DINO ViT-S/16 backbone
# weights from the publishers' direct URLs, verifies them and records digests
# in data/manifests/assets.json. Manual placement is supported:
#   data/downloads/stl10_binary.tar.gz          (or the extracted data/stl10_binary/*.bin)
#   data/weights/dino_deitsmall16_pretrain.pth  (or data/downloads/dino_deitsmall16_pretrain.pth)
# Usage: bash scripts/fetch_assets.sh [--no-download] [--only stl10|teacher] [--delete-tarball]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
"$PY" -m mo433 fetch-assets "$@"
