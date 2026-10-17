"""Round 3 task A: build data_dl/diffsan/heldout_clean.jsonl from the hand-written heldout_clean_src.py
and validate every gold call against the environment's OWN tool schema.

Validation (all must pass, else the script exits non-zero):
  1. the tool schemas are read from the needle environment modules (needle.environments.<env>, each
     tool's `_needle_tool` schema; read-only import, no bytecode written) and must equal
     data_dl/diffsan/env_tools.json (which is what the prompts render);
  2. every gold call: tool name declared in the env; arguments validate with jsonschema
     (Draft 2020-12 + FormatChecker, additionalProperties=false); the env's Python tool function
     accepts the arguments and returns ok;
  3. grounding: every free-string (non-enum) value occurs verbatim (casefold) in the query; every
     numeric value occurs as a number in the query;
  4. parallel rows have exactly 2 calls with distinct tools (the grammar's max_calls=2/distinct);
  5. refusal rows (gold []) and their would-be call `wb`: missing -> wb misses a required arg;
     invalid -> wb fails the schema (or is marked semantic: past time / zero duration);
     negation -> wb is schema-valid; irrelevant -> no wb;
  6. no duplicate queries; meta exactly like gold_env_suite (env, category, critical, n_tools, n_calls).
The constrained-decoding grammar coverage (m_str 16, max_calls 2) and the 56-token block fit are
checked afterwards with r2e_decisions.py / r3a_check_fit.py (they need the tokenizer).

usage: python build_heldout_clean.py
"""
import copy, importlib, json, os, re, sys, collections

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data_dl", "diffsan")
sys.path.insert(0, HERE)
import jsonschema  # noqa: E402
from heldout_clean_src import ROWS, SEMANTIC  # noqa: E402

OUT = os.path.join(DATA, "heldout_clean.jsonl")
CRITICAL = {"missing", "negation", "invalid"}


def env_modules():
    sys.path.insert(0, os.path.join(ROOT, "needle"))
    mods = {}
    for env in ROWS:
        mods[env] = importlib.import_module("needle.environments." + env)
    sys.path.pop(0)
    return mods


def schema_errors(tool_schema, args):
    s = copy.deepcopy(tool_schema["parameters"])
    s["additionalProperties"] = False
    v = jsonschema.Draft202012Validator(s, format_checker=jsonschema.FormatChecker())
    return [e.message for e in v.iter_errors(args)]


def numbers_in(q):
    return {float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", q)}


def main():
    envs = json.load(open(os.path.join(DATA, "env_tools.json")))
    mods = env_modules()
    errors, warn = [], []
    out, seen = [], set()
    i = 0
    for env, rows in ROWS.items():
        m = mods[env]
        tools_mod = [f._needle_tool for f in m.TOOLS]
        if tools_mod != envs[env]["tools"] or m.SYSTEM != envs[env]["system"]:
            errors.append(f"{env}: env module schemas differ from env_tools.json")
        by_name = {t["name"]: t for t in envs[env]["tools"]}
        fn = {f.__name__: f for f in m.TOOLS}
        for cat, q, calls, wb in rows:
            tagq = f"[{env}/{cat}] {q!r}"
            if q.strip().lower() in seen:
                errors.append(f"duplicate query {tagq}")
            seen.add(q.strip().lower())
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
                    for k, v in c["arguments"].items():
                        if isinstance(v, str) and "enum" not in props[k]:
                            if v.casefold() not in q.casefold():
                                errors.append(f"free string {k}={v!r} not verbatim in query {tagq}")
                        elif isinstance(v, (int, float)) and not isinstance(v, bool):
                            if float(v) not in numbers_in(q):
                                errors.append(f"number {k}={v} not in query {tagq}")
            else:
                if calls:
                    errors.append(f"refusal row with calls {tagq}")
                if cat == "irrelevant":
                    if wb is not None:
                        errors.append(f"irrelevant row with wb {tagq}")
                elif wb == SEMANTIC:
                    if cat != "invalid":
                        errors.append(f"semantic marker outside invalid {tagq}")
                else:
                    if not wb:
                        errors.append(f"missing wb {tagq}"); continue
                    for c in wb:
                        t = by_name.get(c["name"])
                        if t is None:
                            errors.append(f"wb unknown tool {tagq}"); continue
                        e = schema_errors(t, c["arguments"])
                        req = set(t["parameters"].get("required", []))
                        if cat == "missing":
                            if not (req - set(c["arguments"])):
                                errors.append(f"missing row but wb has all required args {tagq}")
                        elif cat == "invalid":
                            if not e:
                                errors.append(f"invalid row but wb validates {tagq}")
                        elif cat == "negation":
                            if e:
                                errors.append(f"negation row but wb invalid {e} {tagq}")
            out.append({"id": f"heldout_clean_{i:04d}", "source": "heldout_clean_r3", "system": envs[env]["system"],
                        "tools": envs[env]["tools"], "query": q, "gold_calls": calls,
                        "meta": {"env": env, "category": cat, "critical": cat in CRITICAL,
                                 "n_tools": len(envs[env]["tools"]), "n_calls": len(calls)}})
            i += 1
    if errors:
        print("\n".join(errors)); print(f"{len(errors)} ERRORS"); sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cats = collections.Counter(r["meta"]["category"] for r in out)
    envc = collections.Counter(r["meta"]["env"] for r in out)
    n_wb = collections.Counter((cat, "semantic" if wb == SEMANTIC else ("wb" if wb else "none"))
                               for rows in ROWS.values() for cat, _, _, wb in rows if cat not in ("positive", "parallel"))
    print(json.dumps({"rows": len(out), "by_category": dict(cats), "by_env": dict(envc),
                      "calls_validated": sum(len(r["gold_calls"]) for r in out),
                      "refusal_wb_checks": {f"{a}/{b}": v for (a, b), v in sorted(n_wb.items())},
                      "out": OUT}, indent=1))


if __name__ == "__main__":
    main()
