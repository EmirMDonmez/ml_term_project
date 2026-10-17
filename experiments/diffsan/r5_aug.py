"""Round 5 task A: value-substitution augmentation of the training set (train_r3 rows only).

Why: on heldout_clean / heldout_fresh the diffusion SAN truncates or mangles copied values it
has never seen ('Uptown Funk' -> 'Uptown', 'Purple Rain by Prince' -> 'Purple Rain by',
185 -> 85, 600 -> 684), while on the train distribution its value accuracy is ~1.0: the
template generator draws values from small per-key pools, so the model memorised the pools
instead of learning to copy whatever span stands in the value position.  The block length of
the contiguous layout depends on these value lengths, so this is also a length problem.

What: for every train_r3 call row we build K variants in which argument values are replaced, in
the query AND in the gold call (same text, so the gold value stays a verbatim query span):
  free strings (schema type string, no enum/const/format; value occurs exactly once in the
      query, case-sensitive), w.p. --p-str each:
        time keys  (key name contains 'time')   -> another time phrase of the training set
        phone keys (key name contains 'phone')  -> another phone value of the training set
        content keys (all other free strings)   -> another content value of the training set
            (any key, any env), or a concatenation of two content values, or a contiguous
            sub-span (>= 2 words) of a content value  (novel strings, lengths 1..~12 words)
  integers / numbers (value occurs exactly once as a standalone number in the query) w.p.
      --p-num: a fresh random value inside the schema range (number type: 30% with one decimal).
Constraints: replacement text JSON-safe (no quote / backslash / control chars), no edge , ; :,
<= 16 tokens in isolation (the m_str cap); the new value must be a contiguous atom span of the
new query (r4_decode copy rule), checked with the r4_decode atom regex.  Only training-set text is
used (no held-out text), refusal rows are never modified.
Output: cache/r5_aug.pt  [{id: '<orig id>__aug<k>', meta (+aug info), calls, tools, prompt_ids,
target_ids, target}] in the build_examples format.
"""
import argparse
import json
import os
import random
import re

import torch

import data as D
from common import DATA, CACHE, _rows
from r3_common import load_split
from r4_decode import _ATOM, _bounds, in_range
from constrained import _literal_values

OUT = os.path.join(CACHE, "r5_aug.pt")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
BAD = re.compile(r'["\\\x00-\x1f]')


def kind_of(sc):
    if _literal_values(sc) is not None:
        return "lit"
    typ = sc.get("type", "string")
    if typ in ("integer", "number"):
        return typ
    if typ == "string" and "format" not in sc:
        return "str"
    return "other"


def group_of(key):
    k = key.lower()
    return "time" if "time" in k else "phone" if "phone" in k else "content"


def is_span(query, start, end):
    atoms = [(m.start(), m.end()) for m in _ATOM.finditer(query)]
    return any(a == start for a, _ in atoms) and any(b == end for _, b in atoms)


def num_occ(query, v):
    s = str(v)
    return [m for m in re.finditer(r"(?<![\w.])" + re.escape(s) + r"(?![\w]|\.\d)", query)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--p-str", type=float, default=0.8)
    ap.add_argument("--p-num", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--p-ngram", type=float, default=0.0, help="content: share of n-grams of training query/description words")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tok = D.Tokenizer()
    train, _ = load_split("train_r3", tok)
    keep = {r["id"] for r in train}
    raw = [r for r in _rows(os.path.join(DATA, "synth_env_prompts.jsonl")) if r["id"] in keep]
    pools = {"time": set(), "phone": set(), "content": set()}
    for r in raw:
        props = {t["name"]: (t.get("parameters") or {}).get("properties") or {} for t in r["tools"]}
        for c in r["template_calls"]:
            for k, v in c["arguments"].items():
                if kind_of(props[c["name"]].get(k) or {}) == "str" and isinstance(v, str) and not BAD.search(v):
                    pools[group_of(k)].add(v.strip())
    pools = {g: sorted(x for x in s if x) for g, s in pools.items()}
    words = sorted({w for r in raw for w in WORD.findall(r["query"] + " " + " ".join(t.get("description", "") for t in r["tools"]))})

    def tok_ok(text):
        return 1 <= len(tok.encode(text)) <= 16

    def new_content():
        if rng.random() < a.p_ngram:
            n = rng.choice([1, 1, 2, 2, 2, 3, 3, 4, 5, 6])
            ws = [rng.choice(words) for _ in range(n)]
            if rng.random() < 0.5:
                ws = [w.capitalize() for w in ws]
            return " ".join(ws)
        u = rng.random()
        if u < 0.5:
            s = rng.choice(pools["content"])
        elif u < 0.75:
            s = rng.choice(pools["content"]) + " " + rng.choice(pools["content"])
        else:
            w = rng.choice(pools["content"]).split()
            if len(w) < 3:
                s = " ".join(w)
            else:
                i = rng.randrange(0, len(w) - 1)
                j = rng.randrange(i + 2, len(w) + 1)
                s = " ".join(w[i:j])
        return s.strip(" ,;:")

    def new_num(sc, old):
        lo, lo_x, hi, hi_x = _bounds(sc)
        lo = 0 if lo is None else lo + (1 if lo_x else 0)
        if hi is None:
            hi = max(10, int(abs(float(old)) * 3) + 10)
        elif hi_x:
            hi -= 1
        if hi < lo:
            return None
        for _ in range(20):
            v = rng.randint(lo, hi)
            if sc.get("type") == "number" and rng.random() < 0.3 and v < hi:
                v = v + rng.randint(1, 9) / 10
            if in_range(v, sc) and float(v) != float(old):
                return v
        return None

    out, stats = [], {"rows": 0, "variants": 0, "str_repl": 0, "num_repl": 0, "skipped_nochange": 0}
    for r in raw:
        if not r["template_calls"]:
            continue
        stats["rows"] += 1
        props = {t["name"]: (t.get("parameters") or {}).get("properties") or {} for t in r["tools"]}
        for kk in range(a.k):
            q = r["query"]
            calls = json.loads(json.dumps(r["template_calls"]))
            repl = []                                   # (start, end, new_text, call_i, key, new_value)
            for ci, c in enumerate(calls):
                for k, v in c["arguments"].items():
                    kd = kind_of(props[c["name"]].get(k) or {})
                    if kd == "str" and isinstance(v, str) and q.count(v) == 1 and rng.random() < a.p_str:
                        st = q.index(v)
                        g = group_of(k)
                        for _ in range(10):
                            nv = new_content() if g == "content" else rng.choice(pools[g])
                            if nv and nv != v and not BAD.search(nv) and tok_ok(nv):
                                repl.append((st, st + len(v), nv, ci, k, nv))
                                break
                    elif kd in ("integer", "number") and not isinstance(v, bool) and isinstance(v, (int, float)):
                        occ = num_occ(q, v if not (isinstance(v, float) and v.is_integer()) else int(v))
                        if len(occ) == 1 and rng.random() < a.p_num:
                            nv = new_num(props[c["name"]][k], v)
                            if nv is not None:
                                repl.append((occ[0].start(), occ[0].end(), str(nv), ci, k, nv))
            repl.sort()
            if not repl or any(x[1] > y[0] for x, y in zip(repl, repl[1:])):
                stats["skipped_nochange"] += 1
                continue
            nq, shift, spans = q, 0, []
            for st, en, nt, ci, k, nv in repl:
                nq = nq[:st + shift] + nt + nq[en + shift:]
                spans.append((st + shift, st + shift + len(nt), isinstance(nv, str)))
                shift += len(nt) - (en - st)
                calls[ci]["arguments"][k] = nv
            if not all(is_span(nq, s, e) for s, e, isstr in spans if isstr):
                stats["skipped_nochange"] += 1
                continue
            for st, en, nt, ci, k, nv in repl:
                stats["str_repl" if isinstance(nv, str) else "num_repl"] += 1
            prompt = D.render_prompt(r["tools"], nq, r.get("system"))
            target = D.render_target(calls)
            out.append({"id": f"{r['id']}__aug{kk}", "meta": dict(r.get("meta", {}), aug=True, orig=r["id"]),
                        "calls": calls, "tools": r["tools"], "prompt_ids": tok.encode(prompt),
                        "target_ids": tok.encode(target), "target": target, "query": nq})
            stats["variants"] += 1
    torch.save(out, a.out)
    print(json.dumps(stats), {g: len(p) for g, p in pools.items()})
    for x in rng.sample(out, 12):
        print(x["query"], "->", json.dumps(x["calls"])[:200])


if __name__ == "__main__":
    main()
