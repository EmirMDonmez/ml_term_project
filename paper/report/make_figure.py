#!/usr/bin/env python3
"""README figure (was Fig. 1 of the report until round 7 took its space): exact-match ratio (modified model /
constrained AR) per registered round.

Reads only stored result files (no model is run):
  experiments/diffsan/r{3,4,5}_primary.json, r6_m1_ref.json, r6_primary.json,
  r7_primary.json, r7_refs.json                                           -> ratios and 95% CIs
  data_dl/diffsan/heldout_*.jsonl                                           -> share of refusal rows (floor)
Run:  ../../.venv-torch/bin/python make_figure.py     (writes fig_ratio.pdf, fig_ratio.png and fig_ratio_numbers.json)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.join(ROOT, "experiments", "diffsan")
DATA = os.path.join(ROOT, "data_dl", "diffsan")

# same palette and type as paper/scripts/make_figures.py
C_S1, C_S2, C_M2, C_M3 = "#eb6834", "#1baf7a", "#2a78d6", "#eda100"
C_M4, C_M5 = "#7b4fc9", "#c2417a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False, "axes.edgecolor": INK2,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "errorbar.capsize": 0,
    "pdf.fonttype": 42, "figure.constrained_layout.use": True,
})


def J(name):
    with open(os.path.join(EXP, name)) as fh:
        return json.load(fh)


def floor(split):
    """Exact match of a model that always answers [] = share of rows whose gold is a refusal."""
    with open(os.path.join(DATA, split + ".jsonl")) as fh:
        rows = [json.loads(line) for line in fh]
    return sum(1 for r in rows if not r["gold_calls"]) / len(rows)


def point(d):  # rounds 4-6 files
    return {"ratio": d["ratio"], "ci": d["ratio_ci"], "exact": d["diff_exact"], "ar": d["ar_exact"]}


r3, r4, r5 = J("r3_primary.json"), J("r4_primary.json")["results"], J("r5_primary.json")["results"]
m1, r6 = J("r6_m1_ref.json")["results"], J("r6_primary.json")["results"]
r7, f7 = J("r7_primary.json")["results"], J("r7_refs.json")["results"]
ar3 = r3["baseline"]["exact"]
R = [  # (label, split, AR exact, {series: point})
    ("Round 3\nheldout_clean", "heldout_clean", ar3,
     {S: {"ratio": r3["results"][k]["ratio_vs_constrained_AR"], "ci": r3["results"][k]["ratio_ci95"],
          "exact": r3["results"][k]["exact"], "ar": ar3} for S, k in (("S1", "S=1"), ("S2", "S=2"))}),
    ("Round 4\nheldout_fresh", "heldout_fresh", r4["S1"]["ar_exact"], {S: point(r4[S]) for S in ("S1", "S2")}),
    ("Round 5\nheldout_fresh2", "heldout_fresh2", r5["S1"]["ar_exact"], {S: point(r5[S]) for S in ("S1", "S2")}),
    ("Round 6\nheldout_fresh3", "heldout_fresh3", r6["M3"]["ar_exact"],
     {"S1": point(m1["M1_S1"]), "S2": point(m1["M1_S2"]), "M2": point(r6["M2"]), "M3": point(r6["M3"])}),
    ("Round 7\nheldout_fresh4", "heldout_fresh4", r7["M4"]["ar_exact"],
     {"S1": point(f7["M1_S1"]), "S2": point(f7["M1_S2"]), "M2": point(f7["M2"]), "M3": point(f7["M3"]),
      "M4": point(r7["M4"]), "M5": point(r7["M5"])}),
]
STYLE = {"S1": (C_S1, "o", "M1, $S{=}1$"), "S2": (C_S2, "s", "M1, $S{=}2$"), "M2": (C_M2, "^", "M2"),
         "M3": (C_M3, "D", "M3"), "M4": (C_M4, "v", "M4"), "M5": (C_M5, "p", "M5")}
OFF = {2: {"S1": -0.16, "S2": 0.16}, 4: {"S1": -0.33, "S2": -0.11, "M2": 0.11, "M3": 0.33},
       6: {"S1": -0.375, "S2": -0.225, "M2": -0.075, "M3": 0.075, "M4": 0.225, "M5": 0.375}}

fig, ax = plt.subplots(figsize=(3.5, 1.85))
ax.grid(True, axis="y", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.axhline(1.0, color=INK2, lw=0.6)
ax.axhline(0.9, color=INK, lw=0.9, ls=(0, (4, 2)))
ax.text(-0.45, 0.905, "bar: 0.9 of AR", fontsize=7, va="bottom", ha="left")
numbers = {}
for i, (lab, split, ar, pts) in enumerate(R):
    fl = floor(split) / ar
    numbers[split] = {"ar_exact": ar, "always_refuse_exact": floor(split), "always_refuse_ratio": fl, **pts}
    ax.plot([i - 0.42, i + 0.42], [fl, fl], color=INK2, lw=1.0, ls=(0, (1, 1.2)), zorder=2)
    for key, p in pts.items():
        col, mk, _ = STYLE[key]
        x = i + OFF[len(pts)][key]
        ax.errorbar(x, p["ratio"], yerr=[[p["ratio"] - p["ci"][0]], [p["ci"][1] - p["ratio"]]], fmt=mk,
                    color=col, mec="white", mew=0.5, ms=4.2, elinewidth=1.0, zorder=4)
ax.set_xticks(range(len(R)))
ax.set_xticklabels([r[0].replace("heldout_", "") for r in R])
ax.set_xlim(-0.5, 4.55)
ax.set_ylim(0.4, 1.1)
ax.set_ylabel("Exact match / constrained AR")
h = [Line2D([], [], marker=mk, color=col, mec="white", ls="", ms=5, label=lab) for col, mk, lab in STYLE.values()]
h.append(Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 1.2)), label="always refuse"))
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4, columnspacing=0.8,
          handletextpad=0.3, borderaxespad=0)
fig.savefig(os.path.join(HERE, "fig_ratio.pdf"))
fig.savefig(os.path.join(HERE, "fig_ratio.png"), dpi=220)
with open(os.path.join(HERE, "fig_ratio_numbers.json"), "w") as fh:
    json.dump(numbers, fh, indent=1)

# self-check against the numbers quoted in the report text, Table I and the README
chk = numbers["heldout_fresh3"]
assert abs(chk["always_refuse_exact"] - 0.380) < 5e-4 and abs(chk["always_refuse_ratio"] - 0.7125) < 5e-4
assert abs(chk["M3"]["ratio"] - 0.9125) < 5e-4 and abs(chk["M2"]["ratio"] - 0.6625) < 5e-4
assert abs(numbers["heldout_fresh2"]["S2"]["ratio"] - 0.620) < 5e-4
c7 = numbers["heldout_fresh4"]
assert abs(c7["M4"]["ratio"] - 135 / 190) < 1e-9 and abs(c7["M5"]["ratio"] - 146 / 190) < 1e-9
assert abs(c7["M3"]["ratio"] - 165 / 190) < 1e-9 and abs(c7["always_refuse_exact"] - 0.380) < 5e-4
print(json.dumps({k: {s: round(v[s]["ratio"], 3) for s in STYLE if s in v} | {"floor": round(v["always_refuse_ratio"], 3)}
                  for k, v in numbers.items()}, indent=1))
