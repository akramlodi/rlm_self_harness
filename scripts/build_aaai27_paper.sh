#!/bin/bash
# Compiles aaai27/aaai2027_paper.tex from the repo root, matching the Overleaf
# convention the paper's own \input paths assume (prefixed with "aaai27/"
# because Overleaf compiles from the project root). Invoked by LaTeX Workshop
# (see .vscode/settings.json) so the extension's own cwd choice never matters.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export TEXINPUTS=".:aaai27//:"
export BSTINPUTS=".:aaai27//:"
export BIBINPUTS=".:aaai27//:"
# Prepended: /Library/TeX/texbin (a separate, sparser TeX Live install at
# /usr/local/texlive/2026basic, missing newtx/etc.) is already on PATH ahead
# of anything appended here and would otherwise shadow TinyTeX for every
# binary latexmk shells out to (pdflatex, bibtex, ...).
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"

exec latexmk -pdf -interaction=nonstopmode -synctex=1 -file-line-error \
  -outdir=aaai27/build aaai27/aaai2027_paper.tex
