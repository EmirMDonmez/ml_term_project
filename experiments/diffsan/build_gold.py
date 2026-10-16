"""Build the gold evaluation sets as normalized jsonl rows:
   {id, source, system, tools (Needle JSON-schema list), query, gold_calls, meta}

Sources:
  gold_droidcall.jsonl      mllmTeam/DroidCall  DroidCall_test.jsonl (200 rows, Apache-2.0,
                            https://huggingface.co/datasets/mllmTeam/DroidCall, arXiv:2412.00402)
  gold_mobile_actions.jsonl google/mobile-actions dataset.jsonl rows with metadata=="eval"
                            (961 rows, CC-BY-4.0, https://huggingface.co/datasets/google/mobile-actions)
  gold_env_suite.jsonl      needle/environments/*.py TEST_CASES (192 rows). NOT held out: these
                            ship with the model's repo and are its acceptance suite.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

OUT = os.path.join(D.ROOT, "data_dl/diffsan")


def droidcall():
    rows = []
    path = os.path.join(D.ROOT, "data_dl/droidcall/DroidCall_test.jsonl")
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        tools = [D.droidcall_tool_to_schema(t) for t in r["tools"]]
        gold = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in r["answers"]]
        rows.append({"id": f"droidcall_test_{i:04d}", "source": "droidcall_test", "system": None,
                     "tools": tools, "query": r["query"], "gold_calls": gold,
                     "meta": {"n_tools": len(tools), "n_calls": len(gold),
                              "has_ref": '"#' in json.dumps(gold)}})
    return rows


def mobile_actions(split="eval"):
    rows = []
    path = os.path.join(D.ROOT, "data_dl/mobile_actions/dataset.jsonl")
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        if r["metadata"] != split:
            continue
        msgs = r["messages"]
        dev = next((m["content"] for m in msgs if m["role"] == "developer"), "")
        user = next(m["content"] for m in msgs if m["role"] == "user")
        asst = next(m for m in msgs if m["role"] == "assistant")
        gold = []
        for c in asst.get("tool_calls") or []:
            f = c.get("function", c)
            args = f.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            gold.append({"name": f["name"], "arguments": args})
        tools = [D.mobile_actions_tool_to_schema(t) for t in r["tools"]]
        rows.append({"id": f"mobile_actions_{split}_{i:05d}", "source": f"mobile_actions_{split}",
                     "system": D.mobile_actions_system(dev), "tools": tools, "query": user,
                     "gold_calls": gold, "meta": {"n_tools": len(tools), "n_calls": len(gold),
                                                  "developer": dev}})
    return rows


def env_suite():
    envs = json.load(open(os.path.join(OUT, "env_tools.json")))
    rows = []
    for i, line in enumerate(open(os.path.join(OUT, "env_testcases.jsonl"), encoding="utf-8")):
        r = json.loads(line)
        e = envs[r["env"]]
        rows.append({"id": f"env_suite_{i:04d}", "source": "env_suite", "system": e["system"],
                     "tools": e["tools"], "query": r["query"], "gold_calls": r["calls"],
                     "meta": {"env": r["env"], "category": r["category"], "critical": r["critical"],
                              "n_tools": len(e["tools"]), "n_calls": len(r["calls"])}})
    return rows


def write(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))


if __name__ == "__main__":
    write("gold_droidcall.jsonl", droidcall())
    write("gold_mobile_actions.jsonl", mobile_actions("eval"))
    write("gold_env_suite.jsonl", env_suite())
    # unlabeled public-train prompts for extra teacher labeling (gold kept in the row for reference)
    write("pool_mobile_actions_train.jsonl", mobile_actions("train"))
    tr = []
    path = os.path.join(D.ROOT, "data_dl/droidcall/DroidCall_train.jsonl")
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        tools = [D.droidcall_tool_to_schema(t) for t in r["tools"]]
        gold = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in r["answers"]]
        tr.append({"id": f"droidcall_train_{i:05d}", "source": "droidcall_train", "system": None,
                   "tools": tools, "query": r["query"], "gold_calls": gold,
                   "meta": {"n_tools": len(tools), "n_calls": len(gold)}})
    write("pool_droidcall_train.jsonl", tr)
