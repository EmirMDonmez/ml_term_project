"""Parity follow-up: the official engine ALWAYS returns a `reasoning` string, i.e. its output starts with <think>.
Our free greedy decode only picks <think> ~50% of the time. Here we (a) force the prefix "<think>\n" and greedy-decode,
and (b) score the engine's own output (its reasoning + its function_calls, rendered with the training template) under
our port, per token. Usage: .venv-torch/bin/python -u prefix_decode.py [--depth 20] [--device mps]
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_needle import *
from needle.model.tokenizer import THINK_START

ap = argparse.ArgumentParser(); ap.add_argument("--depth", type=int, default=20); ap.add_argument("--device", default="mps")
ap.add_argument("--max-new", type=int, default=160)
args = ap.parse_args()
tok = Tok(); env = load_env()
official = {r["query"]: r for r in json.load(open(os.path.join(HERE, "official_engine.json")))["records"]}
model, cfg, _ = load_needle(args.depth, args.device, verbose=False)
want = {c["query"]: c["calls"] for c in env["test_cases"]}
res = []
for c in env["test_cases"]:
    q = c["query"]; off = official[q]["response"]
    prompt, _ = render(env, q)
    forced = prompt + THINK_START + "\n"
    out, text, dt, n_prompt = greedy_decode(model, tok, forced, args.device, args.max_new)
    calls = parse_calls(text)
    # (b) engine output under our port
    ex = {"tools": env["tools"], "system": env["system"], "query": q, "reasoning": off.get("reasoning") or "",
          "answers": off.get("function_calls") or []}
    p2, t2 = render_example(ex)
    nll, acc, n_call, n_tot = call_token_loss(model, tok, p2, t2, args.device)
    rec = {"query": q, "category": c["category"], "forced_think_decoded": THINK_START + "\n" + text, "calls": calls,
           "match_env_truth": calls_equal(calls, want[q]), "match_official": calls_equal(calls, off.get("function_calls") or []),
           "official_calls": off.get("function_calls"), "official_reasoning": off.get("reasoning"),
           "nll_of_official_output_nats_per_tok": nll, "argmax_acc_on_official_output": acc, "n_official_output_tokens": n_call,
           "wall_s": dt, "n_new": len(out)}
    res.append(rec)
    print(f"{'OK ' if rec['match_env_truth'] else 'BAD'} truth | {'OK ' if rec['match_official'] else 'BAD'} official | [{c['category']:10s}] {q!r}\n"
          f"      forced-think ours -> {json.dumps(calls)}   (NLL of engine's own output under port: {nll:.3f} nats/tok, argmax-acc {acc:.2f}, {n_call} toks)", flush=True)
s = {"depth": cfg.num_layers, "n": len(res), "forced_think_match_truth": sum(r["match_env_truth"] for r in res),
     "forced_think_match_official": sum(r["match_official"] for r in res),
     "mean_nll_official_output": sum(r["nll_of_official_output_nats_per_tok"] for r in res) / len(res),
     "mean_argmax_acc_official_output": sum(r["argmax_acc_on_official_output"] for r in res) / len(res)}
print(json.dumps(s, indent=1))
json.dump({"summary": s, "results": res}, open(os.path.join(HERE, f"prefix_decode_{cfg.num_layers}L.json"), "w"), indent=1)
log(f"prefix_decode {cfg.num_layers}L: forced-<think> greedy matches truth {s['forced_think_match_truth']}/{s['n']}, official {s['forced_think_match_official']}/{s['n']}; NLL(engine output)={s['mean_nll_official_output']:.3f}")
