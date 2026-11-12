"""Round 5 task A: r4_eval.py (unchanged decoder / scorer) with progress.log lines tagged [r5:<log-tag>].
usage: r5_ckeval.py <r4_eval.py args...>   (e.g. --ckpt ckpt/r5_diff8_s2000.pt --layout contig --rows-file ...)"""
import sys
import r4_eval
from diffusion import log_progress as _lp
r4_eval.log_progress = lambda m, tag="": _lp(m, tag=tag.replace("r4:", "r5:", 1))
if __name__ == "__main__":
    r4_eval.main()
