#!/bin/sh
# Same as run_adam_A.sh at lr 1e-3
cd "$(dirname "$0")"
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 0 --lr 1e-3
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 2 --lr 1e-3
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 2 --lr 1e-3 --ratio 1.0
echo CHAINB_DONE
