# Round 7 pre-registration addendum: M4 replicate seeds 1 and 2

Written 2026-12-02 21:38 by `r7_make_prereg.py addendum`, after the primary heldout_fresh4 run (`r7_primary.json`, `r7_verdicts.json`) and before either seed produced an output on heldout_fresh4 (asserted: no `eval_r7_r7p_seed*` file).
Both seeds use seed 0's configuration unchanged: gamma 0.1, lr 0.0001, horizon 4000, step 2000, `wsrc` = top. No selection, no best-of-seeds; they cannot change a verdict (`r7_prereg.md` 2).

| seed | checkpoint | hc + hf exact |
|---|---|---|
| 0 (primary) | `ckpt/r7_m4_s2000.pt` | 0.5633 (hc 0.5800, hf 0.5467) |
| 1 | `ckpt/r7_m4_seed1_s2000.pt` | 0.5483 (329/600), call rows 0.5457 (203/372) |
| 2 | `ckpt/r7_m4_seed2_s2000.pt` | 0.5450 (327/600), call rows 0.4758 (177/372) |

## sha256

db7db68e3de51648231437e5f88d5245d11827119e92edb0863376a64fe8befd  ckpt/r7_m4_seed1_s2000.pt
9891625517678d8c67c419380a00c829f122e00e70826cd41558f1ab3a2004ef  ckpt/r7_m4_seed2_s2000.pt
