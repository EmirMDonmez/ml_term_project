"""Round 5 task C: build data_dl/diffsan/heldout_fresh2.jsonl (fresh held-out set #3) from the hand-written
heldout_fresh2_src.py and validate it.  Identical validation to build_heldout_fresh.py (r4 task C):

  1. env module schemas (needle.environments.<env>, read-only import, no bytecode) == env_tools.json;
  2. every gold call: declared tool; jsonschema Draft 2020-12 + FormatChecker, additionalProperties=false;
     the env's Python tool function returns ok;
  3. grounding, per gold value (positive/parallel rows):
       free string (non-enum): 'span' if verbatim (case-sensitive) in the query, 'case' if only casefold
       verbatim, 'normalized' otherwise;   number: 'span' if it occurs as a number in the query,
       'number_not_in_query' otherwise.
     A row has value_not_in_query = True iff some value is not 'span'; the src must carry a note
     (5th tuple element) exactly on those rows;
  4. parallel rows: exactly 2 calls, distinct tools (grammar max_calls=2/distinct); positive: 1 call;
  5. refusal rows and their would-be call `wb`: missing -> wb lacks a required arg; invalid -> wb fails the
     schema (or SEMANTIC); for an invalid wb whose only schema errors are on numeric args, that number is
     outside the schema [minimum, maximum]; negation -> wb schema-valid; irrelevant -> no wb;
  6. exact category mix per environment (positive 28, parallel 3, missing 6, irrelevant 5, negation 5,
     invalid 3 = 50) and no duplicate queries;
  7. no query equal (strip+casefold) to a query of synth_env_prompts (train), teacher_synth_env,
     gold_env_suite, heldout_clean or heldout_fresh;
  8. (new, reported) free-string gold values (positive/parallel) that occur casefold in a query of any of the
     reference files above, or equal a free-string gold value of heldout_clean / heldout_fresh.
The near-duplicate / template audit is r3a_overlap.py (vs train, vs gold_env_suite) and r4c_overlap.py (vs
gold_env_suite, teacher_synth_env, heldout_clean, heldout_fresh); token fit is r3a_check_fit.py heldout_fresh2;
grammar coverage r2e_decisions.py heldout_fresh2 (tokenizer / grammar only, no model).
The stale tokenised cache (cache/heldout_fresh2.pt) is deleted whenever the jsonl is (re)written.

usage: python build_heldout_fresh2.py
"""
import copy, importlib, json, os, re, sys, collections

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data_dl", "diffsan")
sys.path.insert(0, HERE)
import jsonschema  # noqa: E402
from heldout_fresh2_src import ROWS, SEMANTIC  # noqa: E402

OUT = os.path.join(DATA, "heldout_fresh2.jsonl")
CACHE = os.path.join(HERE, "cache", "heldout_fresh2.pt")
CRITICAL = {"missing", "negation", "invalid"}
REFS = ("synth_env_prompts.jsonl", "teacher_synth_env.jsonl", "gold_env_suite.jsonl", "heldout_clean.jsonl",
        "heldout_fresh.jsonl")
MIX = {"positive": 28, "parallel": 3, "missing": 6, "irrelevant": 5, "negation": 5, "invalid": 3}


def env_modules():
    sys.path.insert(0, os.path.join(ROOT, "needle"))
    mods = {env: importlib.import_module("needle.environments." + env) for env in ROWS}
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


def rows_q(name):
    with open(os.path.join(DATA, name)) as f:
        return {json.loads(l)["query"].strip().casefold() for l in f}


def main():
    envs = json.load(open(os.path.join(DATA, "env_tools.json")))
    mods = env_modules()
    other = {n: rows_q(n) for n in REFS}
    errors, out, seen = [], [], set()
    inv_reason = collections.Counter()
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
            out.append({"id": f"heldout_fresh2_{i:04d}", "source": "heldout_fresh2_r5", "system": envs[env]["system"],
                        "tools": envs[env]["tools"], "query": q, "gold_calls": calls,
                        "meta": {"env": env, "category": cat, "critical": cat in CRITICAL,
                                 "n_tools": len(envs[env]["tools"]), "n_calls": len(calls)},
                        "value_not_in_query": bool(detail), "value_not_in_query_detail": detail})
            i += 1
    if errors:
        print("\n".join(errors)); print(f"{len(errors)} ERRORS"); sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if os.path.exists(CACHE):
        os.remove(CACHE)
    # ---- grounding statistics (gold values of positive/parallel rows)
    env_tools = {e: {t["name"]: t for t in v["tools"]} for e, v in envs.items()}
    call_rows = [r for r in out if r["gold_calls"]]
    kinds = collections.Counter()
    str_rows = num_rows = val_rows = 0
    str_rows_nq = str_rows_nq_strict = num_rows_nq = 0
    for r in call_rows:
        ks = []
        for c in r["gold_calls"]:
            props = env_tools[r["meta"]["env"]][c["name"]]["parameters"]["properties"]
            for a, v in c["arguments"].items():
                ks.append(value_kind(r["query"], v, props[a]))
        kinds.update(ks)
        sk = []
        for c in r["gold_calls"]:
            props = env_tools[r["meta"]["env"]][c["name"]]["parameters"]["properties"]
            for a, v in c["arguments"].items():
                if isinstance(v, str) and "enum" not in props[a]:
                    sk.append(value_kind(r["query"], v, props[a]))
        nk = [value_kind(r["query"], v, {}) for c in r["gold_calls"] for v in c["arguments"].values()
              if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if ks and any(x != "enum" for x in ks):
            val_rows += 1
        if sk:
            str_rows += 1
            str_rows_nq += any(x != "span" for x in sk)
            str_rows_nq_strict += any(x == "normalized" for x in sk)
        if nk:
            num_rows += 1
            num_rows_nq += any(x != "span" for x in nk)
    ref_text = {n: "\n".join(json.loads(l)["query"].casefold() for l in open(os.path.join(DATA, n))) for n in REFS}
    ref_vals = set()
    for n in ("heldout_clean.jsonl", "heldout_fresh.jsonl"):
        for l in open(os.path.join(DATA, n)):
            r = json.loads(l)
            ek = {(t["name"], k) for t in r["tools"] for k, p in t["parameters"]["properties"].items() if "enum" in p}
            for c in r["gold_calls"]:
                for a, v in c["arguments"].items():
                    if isinstance(v, str) and (c["name"], a) not in ek:
                        ref_vals.add(v.casefold())
    free_vals = []
    for r in call_rows:
        for c in r["gold_calls"]:
            props = env_tools[r["meta"]["env"]][c["name"]]["parameters"]["properties"]
            for a, v in c["arguments"].items():
                if isinstance(v, str) and "enum" not in props[a]:
                    free_vals.append(v)
    seen_in = {n: sorted({v for v in free_vals if v.casefold() in t}) for n, t in ref_text.items()}
    eq_ref_gold = sorted({v for v in free_vals if v.casefold() in ref_vals})
    n_nq = sum(r["value_not_in_query"] for r in out)
    cats = collections.Counter(r["meta"]["category"] for r in out)
    envc = collections.Counter(r["meta"]["env"] for r in out)
    print(json.dumps({"rows": len(out), "by_category": dict(cats), "by_env": dict(envc),
                      "calls_validated": sum(len(r["gold_calls"]) for r in out),
                      "invalid_rows_by_reason": dict(inv_reason),
                      "gold_value_kinds": dict(kinds),
                      "call_rows": len(call_rows),
                      "call_rows_with_nonenum_values": val_rows,
                      "rows_value_not_in_query": n_nq,
                      "share_nonenum_value_rows_all_values_query_spans": round(1 - n_nq / val_rows, 4),
                      "string_valued_rows": str_rows,
                      "string_rows_not_verbatim_span (case or normalized)": [str_rows_nq, round(str_rows_nq / str_rows, 4)],
                      "string_rows_not_even_casefold_span (normalized)": [str_rows_nq_strict, round(str_rows_nq_strict / str_rows, 4)],
                      "number_valued_rows": num_rows,
                      "number_rows_number_not_in_query": [num_rows_nq, round(num_rows_nq / num_rows, 4)],
                      "free_string_values": len(free_vals),
                      "free_values_seen_in_reference_queries": {n: [len(v), v] for n, v in seen_in.items()},
                      "free_values_equal_to_heldout_clean_or_fresh_gold_value": eq_ref_gold,
                      "out": OUT}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
