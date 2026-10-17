"""Round 4 task F (adversarial review), POST-HOC decoder variant: PAD bias at the FILL forwards.

Diagnosis (task E anatomy): 43/59 wrong strings at S=2 are proper prefixes of the gold query span
('Uptown Funk' -> 'Uptown').  In the PAD-slot layout most training slot positions are PAD (values
~3 tokens in 16-wide slots), so the fill marginals over-predict PAD and the sum score truncates.
Fix = classic length penalty: at every FILL forward (forward >= 2, structure already pinned by the
plan forward, tail PADs already fixed) subtract beta from log p(PAD) at the still-masked slot
positions only.  Uses no gold; S=1 (plan == fill) is unchanged by construction.
beta is chosen on heldout_clean (used for development since round 3), then run ONCE on heldout_fresh.
usage: R4F_BETA=1.0 python r4f_padbias.py <r4_eval.py args>
"""
import os
import r4_decode as R
from diffusion import PAD_ID

BETA = float(os.environ.get("R4F_BETA", "0"))
_orig = R.RowDecoder4.update


def update(self, logp):
    if BETA and self.s > 0 and self.pad_fill:
        logp = logp.clone()
        m = (self.c < 0).to(logp.device)
        logp[m, PAD_ID] = logp[m, PAD_ID] - BETA
    return _orig(self, logp)


R.RowDecoder4.update = update

if __name__ == "__main__":
    import r4_eval
    print(f"[r4f_padbias] beta={BETA}", flush=True)
    r4_eval.main()
