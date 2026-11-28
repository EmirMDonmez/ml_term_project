"""Round 7: build data_dl/diffsan/heldout_fresh4.jsonl (fresh held-out set #5; heldout_fresh3 is used) from the
hand-written heldout_fresh4_src.py and validate it.  This is build_heldout_fresh3.py (r6_design.md §5.1) with
heldout_fresh3 added to every reference pool and the output names changed; nothing else differs:

  1. env module schemas (needle.environments.<env>, read-only import, no bytecode) == env_tools.json;
  2. every gold call: declared tool; jsonschema Draft 2020-12 + FormatChecker, additionalProperties=false;
     the env's Python tool function returns ok;
  3. grounding per gold value (span / case / normalized / number_not_in_query); note <=> not all 'span';
  4. parallel rows: exactly 2 calls, distinct tools; positive: 1 call;
  5. refusal rows and their would-be call `wb` (missing / invalid / negation / irrelevant), as in r4/r5;
  6. exact category mix per environment and no duplicate queries;
  7. no query equal (strip+casefold) to a query of any REFS file;
  8. free-string gold values seen in reference queries / equal to an earlier gold value (a REJECTION, step 11);
  9. exact per-env quotas (r6 §5.1): 2-call rows, number_not_in_query rows, string value_not_in_query rows
     (normalized / case), rows with an e-mail value;
 10. len(tok.encode(render_target(calls))) <= 54 for every row;
 11. value novelty: a free-string (non-enum) gold value of a call row is rejected if, casefolded, it equals a
     free-string value of train (template_calls), r5_aug, teacher_synth_env, gold_env_suite, heldout_clean,
     heldout_fresh, heldout_fresh2 or heldout_fresh3, or occurs inside any query of those sets;
 12. unseen-phrasing audit vs every reference pool (train = synth minus gold_env_suite queries, as r3a;
     teacher_synth_env, gold_env_suite, heldout_clean, heldout_fresh, heldout_fresh2, heldout_fresh3): no exact
     query, no masked-template match (same env or any env; r3a/r4c masking), nearest same-tool-list difflib
     ratio < 0.8; mean share of query word 3-grams seen in same-env train <= 0.11 (fresh2 0.109, fresh3 0.053).
Any failure = no jsonl written.  Per-row best ratio and 3-gram share go to r7_fresh4_audit.json.

Freeze guard: once the jsonl is read-only (chmod 444) the builder never writes; it rebuilds in memory and
asserts the bytes equal the frozen file.  `--reach FILE.jsonl` prints the M3-language reach (r6 §3.4; data
only, no model) of any built set.

usage: python build_heldout_fresh4.py            (build + validate + audit)
       python build_heldout_fresh4.py --reach heldout_fresh4.jsonl
"""
import collections, copy, difflib, hashlib, importlib, json, os, re, sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data_dl", "diffsan")
sys.path.insert(0, HERE)
import jsonschema  # noqa: E402

OUT = os.path.join(DATA, "heldout_fresh4.jsonl")
CACHE = os.path.join(HERE, "cache", "heldout_fresh4.pt")
AUDIT = os.path.join(HERE, "r7_fresh4_audit.json")
AUG = os.path.join(HERE, "cache", "r5_aug.pt")
CRITICAL = {"missing", "negation", "invalid"}
REFS = ("synth_env_prompts.jsonl", "teacher_synth_env.jsonl", "gold_env_suite.jsonl", "heldout_clean.jsonl",
        "heldout_fresh.jsonl", "heldout_fresh2.jsonl", "heldout_fresh3.jsonl")
MIX = {"positive": 28, "parallel": 3, "missing": 6, "irrelevant": 5, "negation": 5, "invalid": 3}
ENVS = ("smart_home", "media_player", "productivity", "kitchen_appliance", "wearable", "data_capture")
# §5.1 quotas, counted from heldout_fresh2.jsonl meta / value_not_in_query_detail
Q_NUM = {"smart_home": 2, "media_player": 1, "kitchen_appliance": 2, "data_capture": 2, "productivity": 0, "wearable": 0}
Q_STR = {e: (11, 2) if e == "data_capture" else (0, 0) for e in ENVS}       # (normalized rows, case-only rows)
Q_EMAIL = {e: 6 if e == "data_capture" else 0 for e in ENVS}
Q_2CALL = 3
MAX_TARGET = 54
MAX_RATIO = 0.8
MAX_3GRAM = 0.11
WORDS = re.compile(r"[a-z0-9']+")            # r3a_overlap.words; reproduces fresh2's 0.109 3-gram share


def env_modules(envs):
    sys.path.insert(0, os.path.join(ROOT, "needle"))
    mods = {env: importlib.import_module("needle.environments." + env) for env in envs}
    sys.path.pop(0)
    return mods


def validator(tool_schema):
    s = copy.deepcopy(tool_schema["parameters"])
    s["additionalProperties"] = False
    return jsonschema.Draft202012Validator(s, format_checker=jsonschema.FormatChecker())


def schema_errors(tool_schema, args):
    return [e.message for e in validator(tool_schema).iter_errors(args)]


def numbers_in(q):
    return {float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", q)}


def value_kind(q, v, prop):
    if isinstance(v, str):
        if "enum" in prop:
            return "enum"
        if v in q:
            return "span"
        return "case" if v.casefold() in q.casefold() else "normalized"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return "span" if float(v) in numbers_in(q) else "number_not_in_query"
    return "other"


def rows_of(name):
    with open(os.path.join(DATA, name)) as f:
        return [json.loads(l) for l in f]


def calls_of(r):
    return r.get("gold_calls", r.get("template_calls", r.get("calls"))) or []


def free_values(r):
    """casefolded free-string (non-enum, string) argument values of a row's calls."""
    ek = {(t["name"], k) for t in r["tools"] for k, p in t["parameters"]["properties"].items() if "enum" in p}
    return {v.casefold() for c in calls_of(r) for k, v in c["arguments"].items()
            if isinstance(v, str) and (c["name"], k) not in ek}


# ----------------------------------------------------------------------------- phrasing audit (r3a / r4c defs)
def tkey(r):
    return json.dumps(sorted(t["name"] for t in r["tools"]))


def mask(q, calls):
    q = q.lower()
    for v in sorted((str(v) for c in calls for v in (c.get("arguments") or {}).values()), key=len, reverse=True):
        if v:
            q = q.replace(v.lower(), "<v>")
    return re.sub(r"\d+", "<n>", q).strip()


def nearest(q, pool):
    sm = difflib.SequenceMatcher(None, "", q, autojunk=False)
    best, bq = 0.0, None
    for p in pool:
        sm.set_seq1(p)
        if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
            continue
        x = sm.ratio()
        if x > best:
            best, bq = x, p
    return best, bq


def ngrams(words, n):
    return list(zip(*[words[i:] for i in range(n)]))


def gram_share(q, seen, n):
    g = ngrams(WORDS.findall(q.lower()), n)
    return sum(x in seen for x in g) / len(g) if g else None


def ref_pools():
    """{ref name: rows}; 'train' = synth_env_prompts minus exact gold_env_suite queries (= build_examples('train'))."""
    gq = {r["query"].strip().lower() for r in rows_of("gold_env_suite.jsonl")}
    pools = {"train": [r for r in rows_of("synth_env_prompts.jsonl") if r["query"].strip().lower() not in gq]}
    for n in REFS[1:]:
        pools[n.replace(".jsonl", "")] = rows_of(n)
    return pools


def phrasing_audit(out, pools):
    """per-row audit dicts + summary; errors for exact / masked-template matches and ratio >= MAX_RATIO."""
    errors, per_row = [], []
    idx = {}
    for name, rows in pools.items():
        by_env, tm_env = collections.defaultdict(list), collections.defaultdict(set)
        for r in rows:
            by_env[tkey(r)].append(r["query"].lower())
            tm_env[tkey(r)].add(mask(r["query"], calls_of(r)))
        idx[name] = (by_env, tm_env, set().union(*tm_env.values()),
                     {(tkey(r), r["query"].strip().lower()) for r in rows})
    seen = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in pools["train"]:
        w = WORDS.findall(r["query"].lower())
        for n in (2, 3, 4):
            seen[tkey(r)][n].update(ngrams(w, n))
    for r in out:
        q, k = r["query"], tkey(r)
        m = mask(q, r["gold_calls"])
        o = {"id": r["id"], "env": r["meta"]["env"], "cat": r["meta"]["category"], "query": q,
             "words": len(WORDS.findall(q.lower())), "ratio": {}}
        for name, (by_env, tm_env, tm_any, exact) in idx.items():
            best, bq = nearest(q.lower(), by_env[k])
            o["ratio"][name] = round(best, 4)
            if best >= MAX_RATIO:
                errors.append(f"difflib {best:.3f} >= {MAX_RATIO} vs {name}: {q!r} ~ {bq!r}")
            if (k, q.strip().lower()) in exact:
                errors.append(f"exact query in {name}: {q!r}")
            if m in tm_env[k] or m in tm_any:
                errors.append(f"masked template {m!r} in {name}: {q!r}")
        o["best_ratio"] = max(o["ratio"].values())
        for n in (2, 3, 4):
            o[f"gram{n}"] = gram_share(q, seen[k][n], n)
        per_row.append(o)
    mean = lambda f: round(sum(x for x in map(f, per_row) if x is not None) /
                           sum(1 for x in map(f, per_row) if x is not None), 4)
    summ = {"gram_share_seen_in_same_env_train": {n: mean(lambda o: o[f"gram{n}"]) for n in (2, 3, 4)},
            "words_per_query": mean(lambda o: o["words"]),
            "max_ratio_per_ref": {n: max(o["ratio"][n] for o in per_row) for n in pools},
            "median_ratio_vs_train": sorted(o["ratio"]["train"] for o in per_row)[len(per_row) // 2],
            "max_best_ratio": max(o["best_ratio"] for o in per_row)}
    g3 = summ["gram_share_seen_in_same_env_train"][3]
    if g3 > MAX_3GRAM:
        errors.append(f"mean 3-gram seen share {g3} > {MAX_3GRAM}")
    return errors, per_row, summ


# ----------------------------------------------------------------------------- M3-language reach (§3.4)
def reach_counts(rows, words=True):
    """(reachable call rows, call rows, missing values): every gold value is an enum value, a casefold-equal
    R4.copy_spans text (16 tokens, trim_punct) or a query number (query_numbers(words)) in schema range."""
    import data as D
    import r4_decode as R4
    from constrained import get_vocab
    tok = D.Tokenizer()
    vocab = get_vocab(tok)
    ok = n = 0
    miss = []
    for r in rows:
        if not r["gold_calls"]:
            continue
        n += 1
        q = r["query"]
        spans = None
        nums = {v for v, _ in R4.query_numbers(q, words=words)}
        good = True
        for c in r["gold_calls"]:
            props = next(t for t in r["tools"] if t["name"] == c["name"])["parameters"]["properties"]
            for k, v in c["arguments"].items():
                p = props[k]
                if "enum" in p:
                    hit = v in p["enum"]
                elif isinstance(v, str):
                    if spans is None:
                        spans = {t.casefold() for t, _ in R4.copy_spans(q, tok, vocab, 16, trim_punct=True)}
                    hit = v.casefold() in spans
                else:
                    hit = any(x == float(v) and R4.in_range(x, p) for x in nums)
                if not hit:
                    good = False
                    miss.append((r["id"], c["name"], k, v))
        ok += good
    return ok, n, miss


# ----------------------------------------------------------------------------- build
def build():
    from heldout_fresh4_src import ROWS, SEMANTIC
    import data as D
    tok = D.Tokenizer()
    envs = json.load(open(os.path.join(DATA, "env_tools.json")))
    assert tuple(ROWS) == ENVS, tuple(ROWS)
    mods = env_modules(ROWS)
    other = {n: {r["query"].strip().casefold() for r in rows_of(n)} for n in REFS}
    errors, out, seen = [], [], set()
    inv_reason = collections.Counter()
    tlens = []
    i = 0
    for env, rows in ROWS.items():
        m = mods[env]
        if [f._needle_tool for f in m.TOOLS] != envs[env]["tools"] or m.SYSTEM != envs[env]["system"]:
            errors.append(f"{env}: env module schemas differ from env_tools.json")
        by_name = {t["name"]: t for t in envs[env]["tools"]}
        fn = {f.__name__: f for f in m.TOOLS}
        mix = collections.Counter(r[0] for r in rows)
        if dict(mix) != MIX:
            errors.append(f"{env}: category mix {dict(mix)} != {MIX}")
        for row in rows:
            if len(row) not in (4, 5):
                errors.append(f"bad tuple {row!r}"); continue
            cat, q, calls, wb = row[:4]
            note = row[4] if len(row) == 5 else None
            tagq = f"[{env}/{cat}] {q!r}"
            k = q.strip().casefold()
            if k in seen:
                errors.append(f"duplicate query {tagq}")
            seen.add(k)
            for n, s in other.items():
                if k in s:
                    errors.append(f"query also in {n} {tagq}")
            detail = []
            if cat in ("positive", "parallel"):
                if not calls:
                    errors.append(f"no gold call {tagq}")
                if cat == "parallel" and (len(calls) != 2 or len({c['name'] for c in calls}) != 2):
                    errors.append(f"parallel row must have 2 distinct calls {tagq}")
                if cat == "positive" and len(calls) != 1:
                    errors.append(f"positive row must have 1 call {tagq}")
                for c in calls:
                    t = by_name.get(c["name"])
                    if t is None:
                        errors.append(f"unknown tool {c['name']} {tagq}"); continue
                    e = schema_errors(t, c["arguments"])
                    if e:
                        errors.append(f"schema {e} {tagq}")
                    try:
                        r = fn[c["name"]](**c["arguments"])
                        if not (isinstance(r, dict) and r.get("ok")):
                            errors.append(f"tool fn not ok {r} {tagq}")
                    except Exception as ex:  # noqa: BLE001
                        errors.append(f"tool fn raised {ex!r} {tagq}")
                    props = t["parameters"]["properties"]
                    for a, v in c["arguments"].items():
                        kd = value_kind(q, v, props[a])
                        if kd not in ("span", "enum"):
                            detail.append({"tool": c["name"], "arg": a, "value": v, "kind": kd})
                nq = bool(detail)
                if nq and not note:
                    errors.append(f"value not in query but no note: {detail} {tagq}")
                if note and not nq:
                    errors.append(f"note {note!r} but every value is a query span {tagq}")
                for d in detail:
                    d["note"] = note
            else:
                if note:
                    errors.append(f"note on refusal row {tagq}")
                if calls:
                    errors.append(f"refusal row with calls {tagq}")
                if cat == "irrelevant":
                    if wb is not None:
                        errors.append(f"irrelevant row with wb {tagq}")
                elif wb == SEMANTIC:
                    if cat != "invalid":
                        errors.append(f"semantic marker outside invalid {tagq}")
                    inv_reason["semantic"] += 1
                else:
                    if not wb:
                        errors.append(f"missing wb {tagq}"); continue
                    for c in wb:
                        t = by_name.get(c["name"])
                        if t is None:
                            errors.append(f"wb unknown tool {tagq}"); continue
                        errs = list(validator(t).iter_errors(c["arguments"]))
                        req = set(t["parameters"].get("required", []))
                        if cat == "missing" and not (req - set(c["arguments"])):
                            errors.append(f"missing row but wb has all required args {tagq}")
                        elif cat == "negation" and errs:
                            errors.append(f"negation row but wb invalid {[x.message for x in errs]} {tagq}")
                        elif cat == "invalid":
                            if not errs:
                                errors.append(f"invalid row but wb validates {tagq}"); continue
                            props = t["parameters"]["properties"]
                            num_err = [x for x in errs if x.validator in ("minimum", "maximum")]
                            other_err = [x for x in errs if x.validator not in ("minimum", "maximum")]
                            for a, v in c["arguments"].items():
                                p = props.get(a, {})
                                if isinstance(v, (int, float)) and not isinstance(v, bool) and not other_err:
                                    lo, hi = p.get("minimum", float("-inf")), p.get("maximum", float("inf"))
                                    if lo <= v <= hi:
                                        errors.append(f"invalid row, only numeric errors, but {a}={v} in range {tagq}")
                            inv_reason["numeric_range" if num_err and not other_err else
                                       ("enum" if any(x.validator == "enum" for x in other_err) else "other")] += 1
            target = D.render_target(calls)
            nt = len(tok.encode(target))
            tlens.append(nt)
            if nt > MAX_TARGET:
                errors.append(f"target {nt} tokens > {MAX_TARGET} {tagq}")
            out.append({"id": f"heldout_fresh4_{i:04d}", "source": "heldout_fresh4_r7", "system": envs[env]["system"],
                        "tools": envs[env]["tools"], "query": q, "gold_calls": calls,
                        "meta": {"env": env, "category": cat, "critical": cat in CRITICAL,
                                 "n_tools": len(envs[env]["tools"]), "n_calls": len(calls)},
                        "value_not_in_query": bool(detail), "value_not_in_query_detail": detail})
            i += 1
    errors += quota_errors(out)
    errors += novelty_errors(out)
    return out, errors, inv_reason, max(tlens)


def row_quota(r):
    """(n_calls==2, number_not_in_query, 'normalized'|'case'|None, has e-mail value) of one built row."""
    d = r["value_not_in_query_detail"]
    sk = [x["kind"] for x in d if x["kind"] in ("case", "normalized")]
    return (len(r["gold_calls"]) == 2, any(x["kind"] == "number_not_in_query" for x in d),
            ("normalized" if "normalized" in sk else "case") if sk else None,
            any("email" in c["arguments"] for c in r["gold_calls"]))


def quota_errors(out):
    errors = []
    for env in ENVS:
        qs = [row_quota(r) for r in out if r["meta"]["env"] == env]
        got = {"2call": sum(q[0] for q in qs), "num": sum(q[1] for q in qs),
               "str": (sum(q[2] == "normalized" for q in qs), sum(q[2] == "case" for q in qs)),
               "email": sum(q[3] for q in qs)}
        want = {"2call": Q_2CALL, "num": Q_NUM[env], "str": Q_STR[env], "email": Q_EMAIL[env]}
        if got != want:
            errors.append(f"{env}: quotas {got} != {want}")
    return errors


def novelty_errors(out):
    """step 11: reject free-string gold values seen (casefold) as a value or inside a query of any reference."""
    import torch
    refs = [rows_of(n) for n in REFS] + [torch.load(AUG)]
    pool_vals = set().union(*(free_values(r) for rows in refs for r in rows))
    ref_text = "\n".join(r["query"].casefold() for rows in refs for r in rows)
    errors = []
    for r in out:
        for v in sorted(free_values(r)):
            if v in pool_vals:
                errors.append(f"free value {v!r} equals a reference value ({r['id']} {r['query']!r})")
            elif v in ref_text:
                errors.append(f"free value {v!r} occurs in a reference query ({r['id']} {r['query']!r})")
    return errors


def main():
    if "--reach" in sys.argv:
        rows = rows_of(sys.argv[sys.argv.index("--reach") + 1])
        for w in (True, False):
            ok, n, miss = reach_counts(rows, words=w)
            print(json.dumps({"words": w, "reachable_call_rows": ok, "call_rows": n,
                              "refusal_rows": len(rows) - n, "ceiling": round((ok + len(rows) - n) / len(rows), 4)}))
            if w:
                for x in miss:
                    print("  MISS", *x)
        return
    out, errors, inv_reason, max_t = build()
    a_err, per_row, audit = phrasing_audit(out, ref_pools())
    errors += a_err
    if errors:
        print("\n".join(errors)); print(f"{len(errors)} ERRORS"); sys.exit(1)
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    if os.path.exists(OUT) and not os.access(OUT, os.W_OK):
        assert open(OUT, "rb").read() == blob, "frozen heldout_fresh4.jsonl differs from the src rebuild"
        print("frozen jsonl reproduced byte-for-byte, nothing written")
    else:
        with open(OUT, "wb") as f:
            f.write(blob)
        if os.path.exists(CACHE):
            os.remove(CACHE)
        json.dump({"summary": audit, "rows": per_row}, open(AUDIT, "w"), indent=1, ensure_ascii=False)
    kinds = collections.Counter(x["kind"] for r in out for x in r["value_not_in_query_detail"])
    print(json.dumps({"rows": len(out), "by_category": dict(collections.Counter(r["meta"]["category"] for r in out)),
                      "by_env": dict(collections.Counter(r["meta"]["env"] for r in out)),
                      "calls_validated": sum(len(r["gold_calls"]) for r in out),
                      "invalid_rows_by_reason": dict(inv_reason),
                      "value_not_in_query_rows": sum(r["value_not_in_query"] for r in out),
                      "value_not_in_query_kinds": dict(kinds),
                      "free_string_values": sum(len(free_values(r)) for r in out),
                      "max_target_tokens": max_t,
                      "phrasing_audit": audit,
                      "sha256": hashlib.sha256(blob).hexdigest(), "out": OUT}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
