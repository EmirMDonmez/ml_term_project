"""Label prompt rows with the official Needle 3 AR engine (cactus-needle 3.2.1 python package,
libneedle3 3.3.1 + needle3.cact from Cactus-Compute/needle3) and store distillation targets.

Input rows (jsonl): {id, source, system, tools, query, gold_calls?, ...}
Output rows (jsonl): input fields + {
   teacher: {function_calls, suppressed_calls, reasoning, confidence, prefill_tps, decode_tps,
             validation, wall_s},
   system_text: exact system text the engine saw (incl. its auto 'date:' fact),
   prompt: rendered Needle prompt, target: '<think>..</think><tool_call>..' with the teacher's
   reasoning, target_call: call-only target,
   prompt_ids, target_ids, target_call_ids: SentencePiece ids (no BOS/EOS; see data.Tokenizer.encode_example),
   match: {exact, names, exact_pregate} when gold_calls present }

Caveats (be honest):
  * The engine post-processes the model's raw tokens: grammar-constrained decode, a deterministic
    argument "repair" step, and a confidence/grounding gate that moves a call to suppressed_calls.
    `function_calls` is therefore the shipped product's answer, not the raw LM sample. We cannot
    read the raw tokens through the public API.
  * The engine injects today's date into the system text; prompts record what it actually used.
  * Rows are processed grouped by (tools, system) so the engine is re-initialised rarely.

Usage: python label_teacher.py --inp X.jsonl --out Y.jsonl [--limit N] [--tag name]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("NEEDLE_TELEMETRY", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

PROGRESS = os.path.join(D.ROOT, "experiments/diffsan/progress.log")


def log(msg):
    line = f"{time.strftime('%F %T')} [taskB:teacher] {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    import needle

    tok = D.Tokenizer()
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [r for r in rows if r["id"] not in done]
    # group by toolset to limit engine re-inits
    todo.sort(key=lambda r: (D.compact(r["tools"]), r.get("system") or ""))
    log(f"{args.tag or args.inp}: {len(rows)} rows, {len(done)} already labeled, {len(todo)} to do")

    agents = {}
    n_exact = n_names = n_pregate = n_gold = 0
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as out:
        for i, r in enumerate(todo):
            key = (D.compact(r["tools"]), r.get("system") or "")
            if key not in agents:
                for a in agents.values():
                    a.close()
                agents = {key: needle.Needle(tools=r["tools"], system=r.get("system") or None)}
            agent = agents[key]
            agent.reset()
            t = time.time()
            try:
                resp = agent.complete(r["query"], max_new_tokens=args.max_new_tokens)
                err = None
            except Exception as e:  # keep going, record the failure
                resp, err = {}, repr(e)
            wall = time.time() - t
            calls = resp.get("function_calls") or []
            supp = resp.get("suppressed_calls") or []
            reasoning = resp.get("reasoning") or ""
            system_text = agent._system_text
            prompt = D.render_prompt(r["tools"], r["query"], system_text)
            target = D.render_target(calls, reasoning)
            target_call = D.render_target(calls)
            row = dict(r)
            row.update({
                "teacher": {"function_calls": calls, "suppressed_calls": supp, "reasoning": reasoning,
                            "confidence": resp.get("confidence"), "prefill_tps": resp.get("prefill_tps"),
                            "decode_tps": resp.get("decode_tps"), "validation": resp.get("validation"),
                            "peak_ram_mb": resp.get("peak_ram_mb"), "wall_s": round(wall, 4), "error": err},
                "system_text": system_text, "prompt": prompt, "target": target, "target_call": target_call,
                "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target),
                "target_call_ids": tok.encode(target_call),
            })
            if "gold_calls" in r and r["gold_calls"] is not None:
                gold = r["gold_calls"]
                ex = D.calls_match(calls, gold)
                nm = D.names_match(calls, gold)
                pre = D.calls_match(calls or supp, gold)
                row["match"] = {"exact": ex, "names": nm, "exact_pregate": pre}
                n_gold += 1
                n_exact += ex
                n_names += nm
                n_pregate += pre
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                out.flush()
                el = time.time() - t0
                acc = f" exact={n_exact}/{n_gold}" if n_gold else ""
                log(f"{args.tag}: {i+1}/{len(todo)} done, {el/ (i+1):.3f} s/row,{acc}")
    for a in agents.values():
        a.close()
    if n_gold:
        log(f"{args.tag}: FINAL exact={n_exact}/{n_gold}={n_exact/n_gold:.4f} names={n_names/n_gold:.4f} "
            f"exact_pregate={n_pregate/n_gold:.4f}")


if __name__ == "__main__":
    main()
