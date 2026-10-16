#!/bin/sh
# Dust under AdamW, small model, 2-bit block activations, lr 3e-3 (sequential to limit GPU contention)
cd "$(dirname "$0")"
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 0 --lr 3e-3
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 2 --lr 3e-3
python3 train_compare.py --model small --optimizer adam --steps 200 --population 256 --sites blocks --methods dust --out train_adam.jsonl --bits 2 --lr 3e-3 --ratio 1.0
echo CHAINA_DONE
