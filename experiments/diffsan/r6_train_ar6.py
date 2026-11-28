"""Round 6 AR6 comparator trainer (r6_design.md 3.6): r6_train_m3.py with --arm ar6, so data, sampler, optimizer,
B, warmup, cosine, clip, threads, steps (4000), checkpoints {2000, 3000, 4000} -> ckpt/r6_ar6_sNNNN.pt (r2_ar8
format), LR pilot (--pilot 300) and the extension rule (--decide-extension) are the SAME code as M3.
Loss: next-token CE on the canonical target (common.collate + common.ar_loss, the r2_train AR branch), L 56.

usage: r6_train_ar6.py [--steps 4000] [--lr 1e-4] [--pilot 300] [--smoke] ...   (all r6_train_m3.py options)
"""
import r6_train_m3

if __name__ == "__main__":
    r6_train_m3.main(arm_default="ar6")
