"""Summarize results.jsonl (+ probes/*.jsonl) into results.md and print the tables.

python3 report.py
"""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, 'results.jsonl')
OUT = os.path.join(HERE, 'results.md')


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def label(r):
    m = r['method']
    if m == 'dust':
        s = f"dust P={r['population']} sigma={r['sigma']}"
        if r.get('dec_draws'):
            s += f" +pd{r['dec_draws']}"
        return s
    if m == 'reinforce_loo':
        s = f"reinforce_loo P={r['population']}"
        if r.get('dec_draws'):
            s += f" +pd{r['dec_draws']}"
        return s
    if r.get('tag') == 'anneal':
        return f"soft anneal tau {r['tau']}->{r['anneal']}"
    if m in ('soft', 'ste', 'gumbel'):
        return f"{m} tau={r['tau']}"
    return m


def fwd_equiv(r):
    """Decoder cost per step in forward-pass equivalents (a backward ~ 2 forwards): every arm does one decoder
    forward+backward on its training codes (3); dust / reinforce_loo add P forward-only draws and 3 per +pd draw."""
    return 3 + (r.get('population', 0) or 0) + 3 * (r.get('dec_draws', 0) or 0) \
        if r['method'] in ('dust', 'reinforce_loo') else 3


def med_steps(rs, key):
    vals = [r[key] if r[key] is not None else 10 ** 9 for r in rs]
    med = statistics.median(vals)
    return None if med >= 10 ** 9 else int(med)


def fmt_steps(v):
    return 'never' if v is None else str(v)


def fmt_acc(rs, key):
    v = [r[key] for r in rs]
    return f'{statistics.mean(v):.3f}' + (f' +/- {statistics.stdev(v):.3f}' if len(v) > 1 else '')


def table(recs, group_keys=('lr',), extra_cols=()):
    groups = {}
    for r in recs:
        k = (label(r),) + tuple(r.get(g) for g in group_keys)
        groups.setdefault(k, []).append(r)
    rows = []
    for k, rs in groups.items():
        s99, s100 = med_steps(rs, 'steps_to_99tok'), med_steps(rs, 'steps_to_100exact')
        fwd = rs[0]['fwd_dec_per_step']
        feq = fwd_equiv(rs[0])
        solved = sum(1 for r in rs if r['steps_to_99tok'] is not None)
        rows.append(dict(
            lab=k[0], g=k[1:], n=len(rs), solved=solved, to99=fmt_steps(s99), to100=fmt_steps(s100),
            tok=fmt_acc(rs, 'final_tok_acc'), exact=fmt_acc(rs, 'final_exact_acc'), fwd=fwd,
            fwd99='never' if s99 is None else f'{s99 * fwd:,}', feq=feq,
            feq99='never' if s99 is None else f'{s99 * feq:,}',
            ms=statistics.mean(r['ms_per_step'] for r in rs), wall=statistics.mean(r['wall_s'] for r in rs),
            sort=(s99 if s99 is not None else 10 ** 9, -statistics.mean(r['final_tok_acc'] for r in rs)),
        ))
    rows.sort(key=lambda x: x['sort'])
    gh = ' | '.join(group_keys)
    lines = [f'| method | {gh} | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | '
             'final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | '
             'ms/step | wall s |',
             '|---|' + '---|' * (len(group_keys) + 11)]
    for x in rows:
        g = ' | '.join(f'{v:.0e}' if isinstance(v, float) and v < 0.01 else str(v) for v in x['g'])
        lines.append(f"| {x['lab']} | {g} | {x['n']} ({x['solved']}) | {x['to99']} | {x['to100']} | {x['tok']} | "
                     f"{x['exact']} | {x['fwd']} | {x['fwd99']} | {x['feq']} | {x['feq99']} | {x['ms']:.0f} | {x['wall']:.0f} |")
    return '\n'.join(lines) + '\n'


def best_rows(recs):
    """One row per method (best lr/tau by median steps-to-99, then final acc)."""
    groups = {}
    for r in recs:
        groups.setdefault((label(r), r['lr']), []).append(r)
    best = {}
    for (lab, lr), rs in groups.items():
        s99 = med_steps(rs, 'steps_to_99tok')
        key = (s99 if s99 is not None else 10 ** 9, -statistics.mean(r['final_tok_acc'] for r in rs))
        if lab not in best or key < best[lab][0]:
            best[lab] = (key, rs)
    out = []
    for lab, (_, rs) in best.items():
        out += rs
    return out


def main():
    # results.jsonl (MPS sweep) + results_extra.jsonl (CPU: reinforce_loo, corrected oracle controls), deduplicated
    # by configuration; the oracle rows written before the evaluate() fix (encoder codes instead of oracle codes,
    # < 50% token accuracy) are dropped. merge.py folds the extra file in permanently once the sweep has finished.
    from sweep import key_of
    recs = [r for r in (load(RESULTS) if os.path.exists(RESULTS) else [])
            if not (r['method'] == 'oracle' and r['task'] == 'copy' and r['K'] == 32 and r['final_tok_acc'] < 0.5)]
    seen = {key_of(r) for r in recs}
    extra = os.path.join(HERE, 'results_extra.jsonl')
    recs += [r for r in (load(extra) if os.path.exists(extra) else []) if key_of(r) not in seen]
    md = ['# Discrete-bottleneck benchmark: results', '',
          'Encoder (2-layer bidirectional transformer, d=64) -> per-position **hard argmax** over K codes -> decoder '
          '(2-layer, d=64) that sees ONLY the code embeddings (+ the query token for recall). The decoder is trained by '
          'backprop in every arm; the arms differ only in the estimator that reaches the encoder. Held-out set: 512 '
          'sequences, evaluated every 25 steps with hard argmax in every arm; early stop at 100% held-out exact accuracy. '
          'Batch 64, AdamW (no weight decay), code logits bounded as 6*cos(h, w_k) in every arm (see "Design notes"). '
          '"dec fwd/step" = decoder forward passes per step; every arm also does 1 encoder forward + 1 backward. '
          'dust adds P decoder-only forwards per step (the jitter sits on the encoder output, so the encoder is not re-run); '
          '"+pd8" adds 8 decoder forward+backward on perturbed codes. reinforce_loo = compute-matched REINFORCE: P categorical '
          'samples per position per step with a leave-one-out baseline (same P extra decoder forwards as dust). '
          'Main-grid runs are on MPS with 4 concurrent worker processes; the reinforce_loo and oracle rows were run on CPU '
          '(3 concurrent processes) while the GPU was busy, so ms/step and wall s are only comparable within a device '
          '(the "dec fwd to 99%" column is the device-independent cost). "dec fwd-equiv" counts a decoder backward as 2 forwards '
          '(every arm: 3 for its forward+backward on the training codes; dust/reinforce_loo: + P forward-only draws + 3 per '
          '+pd draw), i.e. the fairer compute ratio, about 2-3x more favourable to dust than raw forward counts. "seeds (solved)" = number of seeds that reached '
          '99% token accuracy; "steps to 99%" is the median over seeds, "never" if the median seed did not get there.', '']
    findings = os.path.join(HERE, 'findings.md')
    if os.path.exists(findings):
        md += [open(findings).read().rstrip(), '']
    sections = [
        ('copy', 32, 0.0, 'copy, K=32 > V=16 (slack regime)', ('lr', 'tau')),
        ('sort', 32, 0.0, 'sort, K=32', ('lr',)),
        ('recall', 32, 0.0, 'recall (8 key/value pairs, one query), K=32', ('lr',)),
        ('compress', 8, 0.0, 'compress (capacity-limited: V=16 tokens, K=8 codes, each token written twice)', ('lr',)),
        ('copy', 16, 0.0, 'copy, K=V=16 (no slack: codebook-collapse regime), no diversity loss', ('lr',)),
        ('copy', 16, 0.3, 'copy, K=V=16, diversity loss 0.3', ('lr',)),
    ]
    for task, K, div, title, gk in sections:
        rs = [r for r in recs if r['task'] == task and r['K'] == K and r.get('diversity', 0.0) == div]
        if not rs:
            continue
        r0 = rs[0]
        md.append(f"## {title}  (L={r0['L']}, V={r0['V']}, K={K}, max {r0['max_steps']} steps, 3 seeds)")
        md.append('')
        if task == 'copy' and K == 32:
            md.append('### best setting per method')
            md.append('')
            md.append(table(best_rows(rs), ('lr', 'tau')))
            md.append('### all settings')
            md.append('')
        md.append(table(rs, gk))
    probes = sorted(glob.glob(os.path.join(HERE, 'probes', '*.jsonl')))
    if probes:
        md.append('## Probes (single seed, copy L=8 V=16, lr 3e-3): how the design was fixed')
        md.append('')
        md.append('Chronological. 00: unbounded linear head, K=16 (everything freezes at the collisions of its random init). '
                  '01: bounded logits 6*cos, K=16 (still collapses). 02: diversity loss / decoder-on-draws / K=32 / lr 1e-3 '
                  '(K=32 slack lets STE and Gumbel solve it; dust still needs a larger sigma). 03: dust variants at K=32 '
                  '(sigma=4, or sigma=2 with the decoder trained on perturbed draws, solve it).')
        md.append('')
        for pth in probes:
            rs = load(pth)
            md.append(f'### {os.path.basename(pth)}')
            md.append('')
            md.append(table(rs, ('K', 'logit_scale', 'diversity', 'tag')))
    text = '\n'.join(md)
    with open(OUT, 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
