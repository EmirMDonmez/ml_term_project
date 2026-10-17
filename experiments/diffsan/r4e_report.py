"""Round 4 task E tables from eval files (diffusion r4_eval files and constrained-AR r4_constrained_ar files).

Output-based error decomposition, the same for both arms (first failing stage):
  parse fail -> refusal-vs-call wrong -> tool names wrong -> #calls / key set wrong -> a value wrong.
Value anatomy (rows with the right structure): wrong values, values with adjacent token repetition (r3_audit
criterion), wrong values whose gold is not a query span / not in the query.
Also: per category, per env, rows with / without `value_not_in_query` (heldout_fresh), in-language rows.
usage: imported by the RESULTS_r4 build (see functions), or
       r4e_report.py --rows-file JSONL --ref AR.json label=file.json ...
"""
import argparse, json, os
from collections import Counter, defaultdict

import data as D
import r4_decode as R

HERE = os.path.dirname(os.path.abspath(__file__))
_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        _TOK = D.Tokenizer()
    return _TOK


def parse(text):
    return D.parse_call(text if D.TOOL_CALL_END in text else text + D.TOOL_CALL_END)


def load(path):
    return json.load(open(path))


def meta_of(split_or_file):
    """id -> (env, category, value_not_in_query, query)"""
    if split_or_file.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(split_or_file)]
        return {r["id"]: (r["meta"].get("env"), r["meta"].get("category"), bool(r.get("value_not_in_query", False)),
                          r["query"]) for r in rows}
    from common import build_examples
    out = {}
    for r in build_examples(split_or_file, tok()):
        q = R.query_of_prompt(r["prompt_ids"], tok())
        out[r["id"]] = (r["meta"].get("env", r["id"].split("_")[1] if "_" in r["id"] else "?"),
                        r["meta"].get("category"), bool(r.get("value_not_in_query", False)), q)
    return out


def stage(r):
    if r["exact"]:
        return "exact"
    got, gold = parse(r["text"]), r["gold"]
    if got is None:
        return "parse fail"
    if (len(got) == 0) != (len(gold) == 0):
        return "refusal-vs-call wrong"
    if sorted(c["name"] for c in got) != sorted(c["name"] for c in gold):
        return "tool names wrong"
    if sorted((c["name"], tuple(sorted(c["arguments"]))) for c in got) != \
       sorted((c["name"], tuple(sorted(c["arguments"]))) for c in gold):
        return "#calls / key set wrong"
    return "structure right, a value wrong"


def value_anatomy(rows, meta):
    c = Counter()
    t = tok()
    for r in rows:
        if stage(r) != "structure right, a value wrong":
            continue
        got = {x["name"]: x["arguments"] for x in parse(r["text"])}
        q = meta[r["id"]][3] if meta and r["id"] in meta else ""
        for g in r["gold"]:
            for k, gv in g["arguments"].items():
                xv = got[g["name"]][k]
                if D._fold(xv) == D._fold(gv):
                    continue
                c["wrong"] += 1
                ids = t.encode(xv) if isinstance(xv, str) else t.encode(json.dumps(xv))
                c["repetition"] += R._rep(ids)
                c["str" if isinstance(gv, str) else "num" if isinstance(gv, (int, float)) and not isinstance(gv, bool) else "other"] += 1
                gs = gv if isinstance(gv, str) else json.dumps(gv)
                c["gold_not_in_query"] += gs not in q
    return dict(c)


def decisions(rows):
    """refusal-vs-call: correct, false refusals (gold call, pred []), false calls (gold [], pred call)."""
    ok = fr = fc = 0
    for r in rows:
        got = parse(r["text"])
        pc = bool(got)                    # None (parse fail) counts as no call
        gc = bool(r["gold"])
        ok += pc == gc
        fr += gc and not pc
        fc += pc and not gc
    return ok, fr, fc


def by(rows, meta, idx):
    d = defaultdict(lambda: [0, 0])
    for r in rows:
        k = meta[r["id"]][idx] if idx is not None else r.get("cat")
        d[k][0] += r["exact"]; d[k][1] += 1
    return {k: (v[0] / v[1], v[1]) for k, v in sorted(d.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="rows jsonl or split name")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    meta = meta_of(a.meta)
    for spec in a.files:
        label, f = spec.split("=", 1)
        rows = load(f)["rows"]
        st = Counter(stage(r) for r in rows)
        print(label, dict(st), value_anatomy(rows, meta), decisions(rows))


if __name__ == "__main__":
    main()
