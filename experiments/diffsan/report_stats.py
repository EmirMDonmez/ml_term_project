"""Summarise the teacher-labeled jsonl files: sizes, token-length distributions, AR teacher
exact-match accuracy per gold set, engine tps, and the grammar-forced ("deterministic") token
share of responses. Writes data_dl/diffsan/stats.json and prints a text report."""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

DD = os.path.join(D.ROOT, "data_dl/diffsan")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def pct(xs, ps=(5, 25, 50, 75, 95, 99)):
    xs = np.asarray(xs, dtype=float)
    if not len(xs):
        return {}
    out = {f"p{p}": float(np.percentile(xs, p)) for p in ps}
    out.update(mean=float(xs.mean()), max=float(xs.max()), min=float(xs.min()), n=int(len(xs)))
    return out


def fmt(d):
    if not d:
        return "n/a"
    return (f"n={d['n']} mean={d['mean']:.1f} p5={d['p5']:.0f} p25={d['p25']:.0f} p50={d['p50']:.0f} "
            f"p75={d["p75"]:.0f} p95={d["p95"]:.0f} p99={d["p99"]:.0f} max={d["max"]:.0f}")


def main():
    tok = D.Tokenizer()
    stats = {}
    lines = []
    files = sorted(glob.glob(os.path.join(DD, "teacher_*.jsonl")))
    for path in files:
        rows = load(path)
        name = os.path.basename(path)[len("teacher_"):-len(".jsonl")]
        s = {"n": len(rows)}
        s["prompt_tokens"] = pct([len(r["prompt_ids"]) for r in rows])
        s["target_tokens_with_reasoning"] = pct([len(r["target_ids"]) for r in rows])
        s["target_tokens_call_only"] = pct([len(r["target_call_ids"]) for r in rows])
        s["reasoning_tokens"] = pct([len(r["target_ids"]) - len(r["target_call_ids"]) for r in rows])
        s["n_calls_teacher"] = dict(Counter(len(r["teacher"]["function_calls"]) for r in rows))
        s["refusal_rate_teacher"] = float(np.mean([len(r["teacher"]["function_calls"]) == 0 for r in rows]))
        s["suppressed_rate"] = float(np.mean([bool(r["teacher"]["suppressed_calls"]) for r in rows]))
        s["errors"] = sum(1 for r in rows if r["teacher"].get("error"))
        tps_p = [r["teacher"]["prefill_tps"] for r in rows if r["teacher"].get("prefill_tps")]
        tps_d = [r["teacher"]["decode_tps"] for r in rows if r["teacher"].get("decode_tps")]
        s["prefill_tps"] = pct(tps_p)
        s["decode_tps"] = pct(tps_d)
        s["wall_s"] = pct([r["teacher"]["wall_s"] for r in rows])
        conf = [r["teacher"]["confidence"] for r in rows if r["teacher"].get("confidence") is not None]
        s["confidence"] = pct(conf)
        # accuracy
        gold = [r for r in rows if "match" in r]
        if gold:
            s["acc_exact"] = float(np.mean([r["match"]["exact"] for r in gold]))
            s["acc_names"] = float(np.mean([r["match"]["names"] for r in gold]))
            s["acc_exact_pregate"] = float(np.mean([r["match"]["exact_pregate"] for r in gold]))
            by = defaultdict(list)
            for r in gold:
                by[f"n_calls={r['meta'].get('n_calls')}"].append(r["match"]["exact"])
                if "category" in r["meta"]:
                    by[f"category={r['meta']['category']}"].append(r["match"]["exact"])
                if "env" in r["meta"]:
                    by[f"env={r['meta']['env']}"].append(r["match"]["exact"])
                if "has_ref" in r["meta"]:
                    by[f"has_ref={r['meta']['has_ref']}"].append(r["match"]["exact"])
                if "n_tools" in r["meta"]:
                    by[f"n_tools={r['meta']['n_tools']}"].append(r["match"]["exact"])
            s["acc_exact_breakdown"] = {k: (round(float(np.mean(v)), 4), len(v)) for k, v in sorted(by.items())}
        # agreement with template intent (synthetic)
        tmpl = [r for r in rows if "template_calls" in r]
        if tmpl:
            s["agree_template_exact"] = float(np.mean([D.calls_match(r["teacher"]["function_calls"], r["template_calls"]) for r in tmpl]))
            by = defaultdict(list)
            for r in tmpl:
                by[r["meta"]["kind"]].append(D.calls_match(r["teacher"]["function_calls"], r["template_calls"]))
            s["agree_template_by_kind"] = {k: (round(float(np.mean(v)), 4), len(v)) for k, v in sorted(by.items())}
        # deterministic / forced token share on the TEACHER's call-only target
        nt = nf = nc = ncf = 0
        cats = Counter()
        nt_nonempty = nf_nonempty = 0
        free_per_resp = []
        for r in rows:
            calls = r["teacher"]["function_calls"]
            try:
                f = D.forced_token_stats(calls, r["tools"], tok)
                c = D.span_categories(calls, r["tools"], tok)
            except Exception as e:  # noqa
                continue
            free_per_resp.append(f["n_tokens"] - f["n_forced"])
            nt += f["n_tokens"]; nf += f["n_forced"]; nc += f["n_chars"]; ncf += f["n_chars_forced"]
            if calls:
                nt_nonempty += f["n_tokens"]; nf_nonempty += f["n_forced"]
            cats.update(c)
        s["free_tokens_per_response"] = pct(free_per_resp)
        s["forced_share_tokens_all"] = nf / nt if nt else None
        s["forced_share_tokens_nonempty_calls"] = nf_nonempty / nt_nonempty if nt_nonempty else None
        s["forced_share_chars_all"] = ncf / nc if nc else None
        tot = sum(cats.values())
        s["span_categories_share"] = {k: round(v / tot, 4) for k, v in cats.items()} if tot else {}
        # same on GOLD calls where available
        if gold:
            gt = gf = 0
            for r in gold:
                try:
                    f = D.forced_token_stats(r["gold_calls"], r["tools"], tok)
                except Exception:
                    continue
                gt += f["n_tokens"]; gf += f["n_forced"]
            s["forced_share_tokens_gold_calls"] = gf / gt if gt else None
        stats[name] = s
        lines.append(f"\n=== {name}  (n={s['n']}, errors={s['errors']})")
        lines.append(f"  prompt tokens            : {fmt(s['prompt_tokens'])}")
        lines.append(f"  target tokens (think+call): {fmt(s['target_tokens_with_reasoning'])}")
        lines.append(f"  target tokens (call only): {fmt(s['target_tokens_call_only'])}")
        lines.append(f"  reasoning tokens         : {fmt(s['reasoning_tokens'])}")
        lines.append(f"  teacher #calls dist      : {s['n_calls_teacher']}  refusal_rate={s['refusal_rate_teacher']:.3f} suppressed_rate={s['suppressed_rate']:.3f}")
        lines.append(f"  engine prefill_tps       : {fmt(s['prefill_tps'])}")
        lines.append(f"  engine decode_tps        : {fmt(s['decode_tps'])}")
        lines.append(f"  wall s / query           : {fmt(s['wall_s'])}")
        lines.append(f"  confidence               : {fmt(s['confidence'])}")
        if gold:
            lines.append(f"  AR teacher exact-match   : {s['acc_exact']:.4f}   names-only: {s['acc_names']:.4f}   exact if gate ignored: {s['acc_exact_pregate']:.4f}")
            for k, v in s["acc_exact_breakdown"].items():
                lines.append(f"      {k:<28} exact={v[0]:.3f} (n={v[1]})")
            lines.append(f"  forced-token share (gold calls): {s.get('forced_share_tokens_gold_calls')}")
        if tmpl:
            lines.append(f"  teacher == template intent: {s['agree_template_exact']:.4f}  by kind {s['agree_template_by_kind']}")
        lines.append(f"  forced-token share (teacher calls): all={s['forced_share_tokens_all']:.4f} "
                     f"non-empty={s['forced_share_tokens_nonempty_calls']}  chars={s['forced_share_chars_all']:.4f}")
        lines.append(f"  free (non-forced) tokens per response: {fmt(s['free_tokens_per_response'])}")
        lines.append(f"  span categories (token share): {s['span_categories_share']}")
    json.dump(stats, open(os.path.join(DD, "stats.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
