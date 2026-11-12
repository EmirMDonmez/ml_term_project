# Team notes for the paper (`paper/main.tex`)

For: Emir Mete Donmez, Yigit Aydogan, Anton Kalinin. Written 2026-10-17, after the second review round
(numbers audit, instructor-style review, citation/LaTeX audit).

The draft is an IEEE conference paper (IEEEtran, English). It currently runs to 17 pages:
- main text: pages 1 to about the middle of page 11 (about 10.3 pages, including 4 full-width tables, Fig. 1 and 5
  single-column figures);
- appendices A–C: pages 11–16 (Dust track, reproducibility, additional results);
- references: pages 15–17 (they share pages with the last appendix floats).

The experiments are frozen. Every number in the paper comes from `experiments/diffsan/PAPER_NUMBERS.md`, the
`RESULTS*.md` files or the raw JSON next to them. `paper/scripts/make_tables.py` and `make_figures.py` recompute
every table and figure from the per-row files and cross-check them (133 table checks, 0 differences; 0 figure
mismatches). Nothing under `experiments/`, `needle/` or `dust/` was modified.

Red `[TEAM: ...]` text in the PDF marks things only you can write. The paper must not be submitted while any of it
remains.

---

## 1. Things you must fill in or personally confirm

| Where | What | Why it is yours |
|---|---|---|
| Author block (`main.tex` l. ~48–56) | Department, university, city, country for all three of you. Add e-mails if the course wants them. | Placeholders. |
| §V-A, red TODO | **Who wrote the three test sets** (`heldout_clean`, `heldout_fresh`, `heldout_fresh2`) and who checked them. The source files call them "written by hand"; the paper now says only "written for this study, not produced by the template generator". If an AI assistant wrote the rows under your supervision, say so here and in the Acknowledgment. | Only you know. The reviewer flagged "hand-written" as a claim that must be exact. |
| Acknowledgment, red TODO | IEEE requires disclosure of AI-generated content (text, code, data, figures) in the acknowledgments. Write exactly what AI assistance was used for: experiment code, test-set rows, figures and table scripts, drafting of this paper. State that the authors checked the results. Add the course name and instructor if wanted. | Policy statement in your name; we did not guess it. |
| App. B, red TODO | Code and data availability: repository URL, or "available on request". | Your decision. |
| Title | Current: "Diffusion Simple Attention Networks for On-Device Tool Calling versus Constrained Autoregression: Prompt-Derived Constraints and Hardware-Dependent Speed". The reviewer's alternative, which states the negative result: "Does Masked Diffusion Pay Off for a Tiny Tool-Calling Simple Attention Network? Prompt-Derived Constraints, Jump-Forward Baselines, and Hardware-Dependent Speed". Pick one. If you change it, also change `\hypersetup{pdftitle=...}`. | Team choice. |
| Contribution statement | The paper has no "author contributions" paragraph. If the course asks who did what, add one sentence per author before the Acknowledgment. Do not let anyone else write it for you. | Only you know. |
| Base paper | The submission form's "Paper Link" (arXiv:2607.18363) is *A Controlled Study of Attention-Only Transformers*, Ndubuaku et al., Cactus Compute, 2026. The paper now says in the Intro, §II and §VII that this is the paper we build on, through its released model Needle 3. Confirm that this matches what you told the instructor. | Course requirement. |

### Numbers in the paper that are NOT in `PAPER_NUMBERS.md`
They were computed or read from the frozen files during the reviews. Each is listed with its source. Check each
one, and add it to `PAPER_NUMBERS.md` if you are allowed to touch that file.

| Number (where) | Source |
|---|---|
| Released 20-layer engine: 0.839 on gold_env_suite (0.651 before its gate), 0.465 on DroidCall (0.500) (§VI-A, Table "Secondary sets") | `RESULTS.md` §3a/3b; `data_dl/diffsan/stats.json` (`acc_exact`, `acc_exact_pregate`) |
| Stutter: 72 wrong values in 60 rows without constraints → 5 with constraints (plain S=2) → 6 in the primary (Contribution 2, §VI-C) | `r5f_tables.md` "Where the rows are lost"; row count recomputed from `eval_r4_r5f_contig_noval_fresh2_S2.json` |
| Sign test p = 1/128 ≈ 0.008 for the 7/0 constraint effect (§VI-C) | exact binomial on 7 discordant rows |
| AR value-refusal arm +2.3 (7/0), post hoc (§VI-C, Fig. 4) | `eval_r5f_xcar_fresh2_copy_range+vr_SNone.json`; Table "Round 5, all arms" |
| AR parse failures on DroidCall: 0.195 (rounds 2–3), 0.17 (round 4), from the 56-token cap (§IV-B) | `eval_r2e_car_r2_ar8_dc_SNone.json`, `eval_r4e_car_dc_copy_range_SNone.json` |
| Rerank rounds 36–288 positions (median 130); single blocks up to 72 (§V-F) | per-row eval file of the primary S=2 arm; `r3_cost.c_of` extrapolates above 56 |
| Engine measurements at k=64 and 72 lie about 1.5% and 3% above the linear extrapolation (§V-F) | `engine_timing.json` run t1b (`marginal_ms`); recomputed in `figures/figure_numbers.json` |
| AR 4.52 forwards on the 64 bench rows in the accuracy run (5.52 in the bench, 4.72 on all 300) (§VI-D, Table "Decode latency") | `eval_r5p_car_fresh2_copy_range_SNone.json` restricted to the 64 bench ids |
| Rerank round alone ≈ 104 ms on CPU (estimate) (§VI-D) | (108.75 − 30.43) / 0.75 from `r5_bench_r5e_bench_fresh2_rep_cpu1.json` |
| Mean L_b 25.9 on the 64 bench rows (§VI-D) | bench summary `L_b_mean` |
| Round-3 McNemar p (post hoc) | Table I note |
| Call-row / refusal-row paired differences −0.366 [−.446, −.290] / −0.018 [−.088, .053] | Table "Round 5, all arms" note |
| Dust cosines over all groups: STE 0.24–0.96, fp32 backprop 0.11–0.91 (App. A) | `experiments/probe_sigma.json` (2-bit, jitter 1.0) |
| Fig. 7 per-category forced shares | `figures/figure_numbers.json` (F5) |
| Hyperparameter table (App. B, `tables/tab_hparams.tex`, hand-written) | training logs listed in the comment at the top of the file |

---

## 2. What each section claims, and where the evidence is

Paths are relative to `experiments/diffsan/` unless noted.

- **Abstract and §I Introduction.** Claims:
  - First masked-diffusion adaptation of a SAN, from Needle 3's AR weights; all 52.2M parameters fine-tuned
    (2k AR + 16k diffusion steps).
  - Value constraints help diffusion: +4.7 in the pre-listed round-4 comparison, +2.3 post hoc on the final set.
    They leave AR unchanged.
  - Diffusion never reaches 90% of constrained AR. Final ratios 0.538 / 0.620. The deficit is on call rows; there is
    no detectable difference on refusal rows.
  - Speed: 4.94× / 1.92× on MPS, 3.23× / 0.81× on CPU, 0.67× / 0.13× in the engine cost model.

  Sources: `PAPER_NUMBERS.md`, `r5_primary.json`, `r4_primary.json`, `r5f_tables.md`, `RESULTS_r5.md` §9, the
  bench JSONs `r5_bench_r5e_bench_fresh2_*.json`.
- **§II Related work.** States what the base paper found (0.47 nats, 0.006 nats, QK-norm, context-grounded vs
  parametric recall, pre-registered prediction), checked on the arXiv abstract page. Says plainly that the DP over
  an automaton is not new (DINGO, Dang & Ermon). Our additions are prompt-derived value languages, batched top-k
  rerank with a learned length, and the constrained-AR comparison. Needle's own engine already uses a byte-level
  grammar (`needle/README.md`). Citation notes: `paper/refs_NOTES.md`.
- **§III Diffusion SAN.** Port, checkpoint, ladder caveat, loss (Eq. 1, token-type weighted, no 1/t), [MASK] and
  engram issues, training layouts, length head. Sources: `paper/notes/method_notes.md` §1–2 (code- and log-grounded),
  `progress.log`, `r*_train.log`.
- **§IV Decoding.** Automaton, copy/range constraints, Viterbi (Eq. 2), heuristic top-k rerank, truncation fix
  (secondary only, not in the primary), constrained AR, cost accounting. Sources: `method_notes.md` §3–6;
  Algorithms 1–2 in App. B (`paper/algorithms/`).
- **§V Setup.** Data (8,984 pool / 8,728 training rows), overlap control, development vs test roles, baselines,
  statistics, pre-registration (round 3 without hashes; rounds 4–5 hashed), timing, engine calibration with all its
  caveats. Sources: `method_notes.md` §7–9, `r3_eval_plan.md`, `r4_prereg.md`, `r5_prereg.md`, `engine_timing.md`.
- **§VI Results.**
  - A: accuracy across rounds (Table I, Fig. 2).
  - B: error stages (Fig. 3, Table "Round 5, all arms").
  - C: ablations (Fig. 4, Table XI).
  - D: speed (Table III, Figs. 5–6).
  - E: forced tokens (Fig. 7).

  Sources: `r5f_tables.md/.json`, `r4e_tables.json`, the bench JSONs, `engine_timing.json`, `r5e_mps_calib.json`,
  `figures/figure_numbers.json`.
- **§VII Discussion.**
  - Why the bandwidth argument fails for this model on CPU.
  - When diffusion could win.
  - Where the bottleneck is: joint structure planning.
  - A hedged link to the SAN study, with no claim that the SAN architecture matters.
  - Evaluation recommendations.
- **§VIII Limitations.** Test sets, selection, training, refusals, speed, scope (no non-SAN control).
- **App. A Dust track.** Sources: `FEASIBILITY.md`, `experiments/discrete/results.md` (+ `findings.md`),
  `experiments/san/dust_san_results.md`, Table "The Dust track".
- **App. B Reproducibility.** SAN facts table, hyperparameter table, Algorithms 1–2, code layout, hashes,
  commands.
- **App. C Additional results.** Data sets table, Fig. 7, secondary sets (with the released-engine reference),
  categories, error stages, ablation ladder.

---

## 3. Suggested split for rewriting in your own voice

Each person rewrites their sections in their own words. Re-check every number against the source column above
while you do it. Then swap and proofread someone else's part. Keep the honesty rules: report failures plainly, keep
every caveat, never say diffusion is faster or as accurate in general.

| Author | Sections | Notes |
|---|---|---|
| **Emir Mete Donmez** | Abstract, I Introduction, II Related work, VII Discussion, IX Conclusion | Owns the story and the positioning against the base paper and DINGO / Dang & Ermon. Decide the title. |
| **Yigit Aydogan** | III Diffusion SAN, IV Decoding, App. B (Reproducibility, hyperparameters, algorithms) | Closest to the code: check Eq. 1–2, the hyperparameter table and the algorithm text against the scripts. |
| **Anton Kalinin** | V Setup, VI Results, VIII Limitations, App. A (Dust), App. C | Owns the numbers: re-run `make_tables.py` / `make_figures.py` and check the tables and figures against the text. |

This is only a suggestion; swap if someone knows a part better. Everyone signs off on the Acknowledgment and on
the test-set authorship sentence together.

---

## 4. Weaknesses a grader may raise, and how to answer

1. **"The method does not work."** Correct, and we say so. The contribution is the careful, pre-registered,
   equally constrained comparison and the hardware-dependent speed result. A weaker AR baseline (unconstrained,
   token by token) would have made diffusion look good. Point to §VII "Evaluating structured-output claims".
2. **"Where is the 'build on a paper'?"** The SAN study (arXiv:2607.18363) and its released model Needle 3: we
   adapt its weights, inherit its architecture issues (engram, ladder, no mask token) and link our copy constraint
   to its context-grounding finding. We did not test a non-SAN control, so we do not claim that the architecture
   matters. Dust was an earlier, negative phase (App. A).
3. **"The Viterbi/automaton decoder is not new."** Agreed, and stated in §II and Contribution 2. What is new: value
   languages derived from the prompt, batched top-k rerank with a learned length, and the AR comparison under the
   same constraints.
4. **"Speed is compared across decoders of different accuracy."** Yes. This is stated in the abstract, Table III,
   Fig. 5 and Limitations. The speed result is about cost regimes, not about a better tool caller.
5. **"MPS is the slowest device, so the 4.94× is irrelevant."** Yes for deployment. We use it as an example of a
   launch-bound regime. The key evidence is that the same code goes from 1.92× (MPS) to 0.81× (CPU) at S=2.
6. **"The engine numbers are not measurements."** They are a calibrated cost model: 20-layer timings applied to 8
   layers, linear extrapolation above 56 positions, and no bidirectional block run in the engine. All of this is
   stated in §V-F. The two measured points beyond 56 lie 1.5–3% above the extrapolation, so the model, if anything,
   slightly favours diffusion.
7. **"Small, possibly AI-written test sets."** Each set has 300 rows. The sets are schema-validated, have zero
   template overlap, and were frozen with hashes (rounds 4–5). Be ready to say exactly who wrote them; this must
   match the Acknowledgment.
8. **"The selection was noise."** Yes: 2 of 600 rows, and the order reversed on the test set. This is reported. The
   final verdict does not depend on it: every eligible arm fails the 0.9 bar.
9. **"Post-hoc arms."** Every post-hoc arm is labelled (x / hollow marker). The headline numbers are the registered
   primaries only. The 0.400 and 0.766 arms are explicitly not the headline.
10. **"Unfair to diffusion: wrong layout, too little training."** The diffusion model got 16k more steps than the AR
    comparator, an asymmetry that favours diffusion. The oracle-length arm shows that even a perfect length
    predictor leaves call rows at 0.68 of AR.
11. **"One seed, one laptop."** Yes, stated in Limitations. The paired intervals are wide but exclude 0.9 in every
    primary comparison.
12. **"Round 3 pre-registration has no hashes."** Stated. Rounds 4–5 are hashed and the hashes still match.
13. **"Paper is longer than 8 pages."** The main text is about 10.3 pages after moving Algorithm 1, the data-set
    table, the SAN table, the hyperparameter table and Fig. 7 to the appendix. If the instructor insists on 8, the
    next moves are:
    - Fig. 6 (cost vs positions) or Fig. 3 (error stages) to the appendix;
    - shorten §V-A (overlap control) and the speed caveats in §VI-D;
    - drop the "Where the bottleneck is" paragraph.

---

## 5. How to rebuild

From the project root (`TermProject/`):

```
# tables (reads experiments/ and data_dl/, writes paper/tables/*.tex and tables/recompute_checks.txt)
python3 paper/scripts/make_tables.py        # expect: "133 checks, 0 differences"

# figures (writes paper/figures/F1..F6 *.pdf and figure_numbers.json)
python3 paper/scripts/make_figures.py       # expect: "0 mismatch(es) against the experiments' summary files"

# PDF
cd paper
latexmk -pdf main.tex                       # pdflatex + bibtex; clean with: latexmk -C
```

- Python 3.11 with numpy and matplotlib (the system `python3` on this Mac works).
- Neither script writes anything under `experiments/`, `needle/` or `dust/`.
- `tables/tab_hparams.tex` and `figures/overview.tex` (Fig. 1, TikZ) are hand-written. Edit them directly.
- Every other `tables/tab_*.tex` is generated: edit `make_tables.py`, not the `.tex`.
- Build check at the time of writing:
  - 0 errors, 0 undefined references or citations, 0 BibTeX warnings, 0 overfull boxes;
  - 16 underfull boxes, all cosmetic (narrow table cells and stretched columns);
  - all fonts embedded, no Type 3 fonts.
- Before submission, delete the `\TODO` macro definition. The build then fails at any `\TODO` you missed.

---

## 6. Review findings: what was applied and what was not

**Applied:**
- **Numbers audit:** all 17 findings fixed in the text or the tables.
- **Instructor review:**
  - P0-1 to P0-6, plus P0-8 as a reference row with caveats.
  - P1-9 to P1-16: hyperparameter table, Eq. 1–2, max-marginal definition, jargon, S definition, the 0.766 label,
    citations for the "common argument", the C2 explanation, GENRE / DAEDAL / speculative decoding, the statistics
    wording and the sign test.
  - P2-17 in part, and P2-18 to P2-22.
- **Citation/LaTeX audit:**
  - all four citation errors;
  - the missing citations;
  - the bib metadata;
  - appendices before the references;
  - T1 fontenc and PDF metadata;
  - keyword order;
  - breakable set names;
  - forward reference to Fig. 1;
  - Table I moved to the end of §V;
  - long captions moved into notes;
  - App. B layout.

**Not applied, or applied differently:**
- **Not added to `PAPER_NUMBERS.md`** (the released-engine score and the other new numbers): `experiments/` is
  frozen and must not be modified. The new numbers are documented in §1 above and in `tables/SOURCES.md`.
- **Test-set authorship and AI disclosure:** left as red TODOs. We will not guess who wrote what.
- **"To our knowledge none of these compare against constrained AR":** not written, since it was not verified.
  The paper only states what we add.
- **Length:** only partly reduced (about 10.3 pages, not 8). The required additions (base-paper paragraph,
  positioning, equations, released-engine reference, bottleneck paragraph, caveats) added about 450 words. We moved
  floats to the appendix rather than cutting results.
- **Figure text:** raised from 6–6.5 pt to 7 pt, not 8 pt. At 8 pt the annotations overlap in a 3.5-inch column.
  Axis labels are 8 pt and tick labels 7.5 pt.
- **Fig. 6a:** the region k>56 is shaded and labelled "cost model extrapolates", not "extrapolated". The engine
  actually has measured points at k=64 and 72, which are drawn.
- **Fig. 2:** the direct "upper bound" label was removed because it collided with CI bars at 7 pt. The legend
  explains the hollow markers.
- **References:** they now share pages with the last appendix floats. A `\clearpage` before them left two
  near-empty float pages.
