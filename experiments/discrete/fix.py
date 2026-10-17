"""Re-runs invalidated by the review fix, plus two tuning extensions (all CPU; the GPU is shared).

Fix: dust / reinforce_loo returned an encoder error on the SUMMED-loss scale (B*T_out = 512x the mean-loss gradient
the backprop arms use). Adam is scale-invariant, so rows with diversity = 0 are unaffected, but with diversity 0.3 the
diversity term was effectively 0.3/512 (the old div 0 / div 0.3 rows are near-identical). Re-run: copy K=V=16,
diversity 0.3, dust (both variants, best copy settings) and reinforce_loo, 3 seeds.
Tuning extensions: Gumbel-ST tau = 2.0 (lr 1e-3, 3e-3) and reinforce_loo lr 1e-2 on copy K=32 (edge of the grid).
Rows go to results_fix.jsonl with est_version=2; `python3 fix.py --apply` replaces the invalidated rows in
results.jsonl (old rows are kept in results_invalidated.jsonl).

python3 fix.py --workers 6 && python3 fix.py --apply
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import defaults, run_one  # noqa: E402
from sweep import SCALE, key_of  # noqa: E402

OUT = os.path.join(HERE, 'results_fix.jsonl')
LOG = os.path.join(HERE, 'fix.log')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def base(task='copy', K=32):
    return dict(task=task, L=8, V=16, K=K, steps=2000, device='cpu', eval_every=25, batch=64, d=64,
                logit_scale=SCALE)


def configs():
    c = []
    for seed in (0, 1, 2):
        b16 = dict(base(K=16), diversity=0.3, seed=seed)
        c.append(dict(b16, method='dust', population=64, sigma=2.0, dec_draws=8, tag='pd', lr=3e-3))
        c.append(dict(b16, method='dust', population=64, sigma=4.0, dec_draws=0, tag='', lr=1e-3))
        c.append(dict(b16, method='reinforce_loo', population=64, dec_draws=0, tag='', lr=1e-3, chunk=64))
        c.append(dict(base(), method='reinforce_loo', population=64, dec_draws=0, tag='', lr=1e-2, chunk=64, seed=seed))
        for lr in (1e-3, 3e-3):
            c.append(dict(base(), method='gumbel', tau=2.0, lr=lr, seed=seed))
    return c


def worker(kw):
    import torch
    torch.set_num_threads(2)
    try:
        rec = run_one(defaults(**kw, out=None, quiet=True), log=lambda *_: None)
        rec['est_version'] = 2
        return rec
    except Exception as e:
        return dict(kw, error=repr(e))


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def run(workers):
    done = {key_of(r) for r in load(OUT)}
    todo = [kw for kw in configs() if key_of(dict(defaults(**kw).__dict__)) not in done]
    # cheap runs last so the long ones start first
    todo.sort(key=lambda kw: kw['method'] == 'gumbel')
    log(f'{len(todo)} runs to do')
    t0 = time.monotonic()
    with get_context('spawn').Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(worker, todo), 1):
            if 'error' in rec:
                log(f'ERROR {rec}')
                continue
            with open(OUT, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            log(f'{i}/{len(todo)} {rec["task"]} K={rec["K"]} {rec["method"]} P={rec["population"]} sig={rec["sigma"]} '
                f'dd={rec["dec_draws"]} lr={rec["lr"]:.0e} tau={rec["tau"]} div={rec["diversity"]} s={rec["seed"]} '
                f'steps={rec["steps_run"]} tok={rec["final_tok_acc"]:.3f} exact={rec["final_exact_acc"]:.3f} '
                f'to99={rec["steps_to_99tok"]} {rec["wall_s"]:.0f}s (elapsed {time.monotonic() - t0:.0f}s)')


def apply():
    main_p, bad_p = os.path.join(HERE, 'results.jsonl'), os.path.join(HERE, 'results_invalidated.jsonl')
    main, fix = load(main_p), load(OUT)
    invalid = lambda r: (r['method'] in ('dust', 'reinforce_loo') and r.get('diversity', 0) > 0
                         and r.get('est_version', 1) < 2)
    bad = [r for r in main if invalid(r)]
    keep = [r for r in main if not invalid(r)]
    have = {key_of(r) for r in keep}
    new = [r for r in fix if key_of(r) not in have]
    with open(bad_p, 'a') as f:
        for r in bad:
            f.write(json.dumps(r) + '\n')
    with open(main_p, 'w') as f:
        for r in keep + new:
            f.write(json.dumps(r) + '\n')
    print(f'moved {len(bad)} invalidated rows to results_invalidated.jsonl, added {len(new)}, total {len(keep) + len(new)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    apply() if a.apply else run(a.workers)
