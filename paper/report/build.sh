#!/bin/sh
# Builds report.pdf (4 pages). Fig. 1 is regenerated only if fig_ratio.pdf is missing.
set -e
cd "$(dirname "$0")"
[ -f fig_ratio.pdf ] || ../../.venv-torch/bin/python make_figure.py
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
pdfinfo report.pdf | grep Pages
