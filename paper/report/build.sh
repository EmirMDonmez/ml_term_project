#!/bin/sh
# Builds report.pdf (4 pages). The report includes no figure; make_figure.py makes the README figure.
set -e
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
pdfinfo report.pdf | grep Pages
