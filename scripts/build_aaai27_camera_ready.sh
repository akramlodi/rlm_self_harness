#!/bin/bash
# Compiles aaai27/aaai2027_camera_ready.tex from the repo root, matching the
# Overleaf convention the paper's own \input paths assume (prefixed with
# "aaai27/" because Overleaf compiles from the project root). Mirrors
# build_aaai27_paper.sh exactly, targeting the merged main-paper-plus-appendix
# camera-ready document instead of the submission-only main paper.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export TEXINPUTS=".:aaai27//:"
export BSTINPUTS=".:aaai27//:"
export BIBINPUTS=".:aaai27//:"
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"

exec latexmk -pdf -interaction=nonstopmode -synctex=1 -file-line-error \
  -outdir=aaai27/build aaai27/aaai2027_camera_ready.tex
