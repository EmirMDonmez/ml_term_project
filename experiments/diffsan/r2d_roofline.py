"""Round 2 task D: roofline speedup estimate from the official engine's prefill / decode throughput.

Model (batch 1, prompt already in the KV cache for the decode-only number):
  R_p = engine prefill throughput (tok/s, compute-bound: many positions per forward)
  R_d = engine decode throughput  (tok/s, bandwidth-bound: one position per forward)
  L   = response tokens AR has to emit (call-only target incl. <|im_end|>)
  L_b = diffusion block length (= L with an oracle length, = 56 as trained / deployed)
  S   = denoising forwards (skeleton: 1 plan + fill forwards actually used)
  f   = fraction of response tokens forced by the grammar (stats.json forced_share_tokens_all)

  T_AR      = L / R_d                                   (each token = one decode forward)
  T_AR_JF   = (1-f) L / R_d + f L / R_p                 (AR + jump-forward: forced runs prefilled)
  T_diff    = S * L_b / R_p  +  c_ovh                   (each denoising forward = prefill of L_b positions)
  c_ovh     = n_free * t_g                              (forced-token / grammar bookkeeping: per filled
                                                          free position; 0 for an ideal native mask)
  speedup_decode = T_AR / T_diff = (R_p / R_d) * (L / L_b) / S      when c_ovh = 0
  speedup_e2e    = (P/R_p + T_AR) / (P/R_p + T_diff)   (prompt prefill of P tokens counted for both)

Assumption that makes it a ROOFLINE (upper bound for diffusion): a forward over only L_b <= 56
positions runs at the long-prompt prefill throughput R_p (measured on 70-680-token prompts).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STATS = json.load(open(os.path.join(ROOT, "data_dl", "diffsan", "stats.json")))
ENGINE = json.load(open(os.path.join(HERE, "official_engine.json")))["summary"]


def tps_sources():
    s = STATS
    return {
        "env_suite_median": (s["gold_env_suite"]["prefill_tps"]["p50"], s["gold_env_suite"]["decode_tps"]["p50"]),
        "droidcall_median": (s["gold_droidcall"]["prefill_tps"]["p50"], s["gold_droidcall"]["decode_tps"]["p50"]),
        "smart_home32_mean": (ENGINE["mean_prefill_tps"], ENGINE["mean_decode_tps"]),
    }


def roofline(Rp, Rd, L, Lb, S, f=0.0, n_free=0.0, t_g=0.0, P=0):
    t_ar = L / Rd
    t_jf = (1 - f) * L / Rd + f * L / Rp
    t_df = S * Lb / Rp + n_free * t_g
    pre = P / Rp
    return {"T_AR_ms": 1e3 * t_ar, "T_AR_JF_ms": 1e3 * t_jf, "T_diff_ms": 1e3 * t_df,
            "speedup_decode": t_ar / t_df, "speedup_decode_vs_JF": t_jf / t_df,
            "speedup_e2e": (pre + t_ar) / (pre + t_df) if P else None}


if __name__ == "__main__":
    f = STATS["gold_env_suite"]["forced_share_tokens_all"]
    for name, (Rp, Rd) in tps_sources().items():
        print(name, Rp, Rd, "Rp/Rd", Rp / Rd)
        for L, Lb in ((18, 18), (37, 37), (18, 56)):
            print("  L", L, "Lb", Lb, {S: round(roofline(Rp, Rd, L, Lb, S, f, P=524)["speedup_decode"], 3)
                                       for S in (1, 2, 4, 8, 16)})
