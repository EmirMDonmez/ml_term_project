"""Audit of 2026-12-02: accuracy of the M2 width head per slot kind.  Read-only, CPU, 1 thread.
  audit_width.py stored      widths stored in the round-6 gold-structure eval files (heldout_fresh3 / fresh2, SEEN)
  audit_width.py feats_dev   the head on the 256 dev rows (cache/r6_feats_*.pt), with the share of values seen in training
  audit_width.py feats_hc    the head on heldout_clean / heldout_fresh
Output of the first two: audit_width.out
"""
import sys, os, json, time, collections
import torch
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import data as D, r6_common as C, r6_decode as X, r6_feats as RF
tok = D.Tokenizer()
t0 = time.time()
which = sys.argv[1]
headp = sys.argv[2] if len(sys.argv) > 2 else "ckpt/r6_m2_heads_s1000.pt"

def kinds_gold(r):
    rv = {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}
    g = X.grammar(rv, tok)
    gs = C.row_targets(r, tok)
    st = gs["structure"]
    out = {}
    for s, w in gs["widths"].items():
        uid = C.uid_of(st, r["tools"], s)
        out[s] = (g.slots[uid]["kind"], w, C.slot_widths(g, uid), gs["values"][s])
    return st, g, out

def report(name, recs):
    # recs: list of (kind, gold_w, pred_w or None)
    by = collections.defaultdict(list)
    for k, gw, pw in recs: by[k].append((gw, pw))
    for k, v in sorted(by.items()):
        n = len(v); ok = sum(g == p for g, p in v)
        maj = collections.Counter(g for g, _ in v).most_common(1)[0]
        print(f"  {name} kind={k}: {ok}/{n} = {ok/n:.3f}   majority-constant width {maj[0]}: {maj[1]}/{n} = {maj[1]/n:.3f}   gold dist {dict(sorted(collections.Counter(g for g,_ in v).items()))}  pred dist {dict(sorted(collections.Counter(p for _,p in v).items(), key=lambda x: str(x[0])))}")
    s = [(g, p) for k in by for g, p in by[k] if k in ("copy", "str_free")]
    if s: print(f"  {name} STRING(copy+str_free): {sum(g==p for g,p in s)}/{len(s)} = {sum(g==p for g,p in s)/len(s):.3f}")
    a = [(g, p) for k in by for g, p in by[k]]
    print(f"  {name} ALL: {sum(g==p for g,p in a)}/{len(a)} = {sum(g==p for g,p in a)/len(a):.3f}")

if which == "stored":
    for f, split in [("eval_r6_r6fix_os_m2.json", "heldout_fresh3"), ("eval_r6_r6p_os_m2.json", "heldout_fresh3"), ("eval_r6_r6fix2_os_m2.json", "heldout_fresh2")]:
        d = json.load(open(f)); assert d["summary"]["split"] == split
        rows = {r["id"]: r for r in C.load_rows(split, tok)}
        recs = []; nrow = 0; rows_all_str_ok = 0; rows_with_str = 0
        for e in d["rows"]:
            r = rows[e["id"]]
            st, g, kg = kinds_gold(r)
            if e["widths"] is None: 
                for s, (k, gw, al, v) in kg.items(): recs.append((k, gw, None))
                continue
            nrow += 1
            pw = e["widths"]
            assert set(pw) == {f"{t}.{k}" for t, k in kg}, (e["id"], pw, kg.keys())
            okrow = True; has = False
            for s, (k, gw, al, v) in kg.items():
                recs.append((k, gw, pw[f"{s[0]}.{s[1]}"]))
                if k in ("copy", "str_free"):
                    has = True; okrow &= pw[f"{s[0]}.{s[1]}"] == gw
            rows_with_str += has; rows_all_str_ok += has and okrow
        print(f"{f} ({split}) rows {len(d['rows'])} with widths {nrow} exact {sum(e['exact'] for e in d['rows'])}; rows with a string slot {rows_with_str}, all string widths right {rows_all_str_ok}")
        report(split + " stored(masked)", recs)
        print(f"  t={time.time()-t0:.0f}s")
else:
    sd = torch.load(headp, map_location="cpu")
    head = C.load_head(sd); head.eval()
    print("head", headp, "step", sd.get("step"), "trunk", sd.get("trunk"), "feats", sd.get("feats"))
    cache = torch.load(sd.get("feats") if os.path.exists(str(sd.get("feats"))) else "cache/r6_feats_c6d4441e.pt", weights_only=False)
    Fz = RF.Feats(cache)
    print("cache splits rows", len(Fz.at), "ckpt_sha8", cache["ckpt_sha8"], "has fresh3:", any("fresh3" in i for i in Fz.at), "has fresh4:", any("fresh4" in i for i in Fz.at), f"t={time.time()-t0:.0f}s")
    train_vals = None
    if which == "feats_dev":
        tr = C.load_rows("train_r3", tok)
        train_vals = set(str(v) for r in tr for c in r["calls"] for v in (c.get("arguments") or {}).values() if isinstance(v, str))
        print("train rows", len(tr), "distinct train string arg values", len(train_vals))
    for split in (["dev"] if which == "feats_dev" else ["heldout_clean", "heldout_fresh"]):
        rows = [r for r in C.load_rows(split, tok) if r["seg_ok"] and r["id"] in Fz.at]
        recs_u, recs_m = [], []; seen = tot = 0
        with torch.no_grad():
            for r in rows:
                if not r["calls"]: continue
                st, g, kg = kinds_gold(r)
                slots = [s for s in kg if kg[s][1] <= C.N_WIDTH]
                if not slots: continue
                f = Fz.row(r["id"])
                u = head.context(f["h_last"])
                wl = C.width_logits_row(head, f, C.slot_z(head, f, u, slots))
                pu = (wl.argmax(-1) + 1).tolist()
                pm = C.choose_widths(wl, slots, {s: (kg[s][2] or list(range(1, 17))) for s in slots})
                for s, a in zip(slots, pu):
                    recs_u.append((kg[s][0], kg[s][1], a)); recs_m.append((kg[s][0], kg[s][1], pm[s]))
                    if train_vals is not None and kg[s][0] in ("copy", "str_free"):
                        tot += 1; seen += str(kg[s][3]) in train_vals
        print(f"{split}: rows {len(rows)}")
        report(split + " unmasked", recs_u); report(split + " masked-to-feasible", recs_m)
        if train_vals is not None: print(f"  dev string slots whose gold value occurs as a train string arg value: {seen}/{tot}")
        print(f"  t={time.time()-t0:.0f}s")
