"""Extra arms run on CPU (the MPS pool was busy with sweep.py): the compute-matched REINFORCE baseline
(reinforce_loo, P=64 categorical samples + leave-one-out baseline, with and without 8 decoder draws) and
the corrected oracle controls (run.py's evaluate() used to score the oracle arm with the encoder's argmax
codes, so the old oracle rows were garbage). Records go to results_extra.jsonl; merge.py folds them into
results.jsonl.

python3 extra.py --workers 3
"""
import argparse
import json
import os
import statistics
import sys
import time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import defaults, run_one  # noqa: E402
from sweep import KEYS, SCALE, key_of  # noqa: E402

RESULTS = os.path.join(HERE, 'results_extra.jsonl')
LOG = os.path.join(HERE, 'extra.log')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def load():
    if not os.path.exists(RESULTS):
        return []
    with open(RESULTS) as f:
        return [json.loads(l) for l in f if l.strip()]


def normalize(kw):
    rec = dict(kw)
    pop = kw['method'] in ('dust', 'reinforce_loo')
    rec['population'] = kw.get('population', 64) if pop else 0
    rec['sigma'] = kw.get('sigma', 1.0) if kw['method'] == 'dust' else None
    rec['dec_draws'] = kw.get('dec_draws', 0) if pop else 0
    rec.setdefault('tau', 1.0); rec.setdefault('anneal', 0.0); rec.setdefault('credit', 'task')
    rec.setdefault('logit_scale', SCALE); rec.setdefault('diversity', 0.0); rec.setdefault('tag', '')
    return rec


def worker(kw):
    cfg = defaults(**kw, out=None, quiet=True)
    try:
        return run_one(cfg, log=lambda *_: None)
    except Exception as e:
        return dict(kw, error=repr(e))


def run_batch(configs, workers):
    done = {key_of(r) for r in load()}
    todo = [kw for kw in configs if key_of(normalize(kw)) not in done]
    log(f'{len(todo)} runs to do ({len(configs) - len(todo)} already done)')
    if not todo:
        return
    t0 = time.monotonic()
    with get_context('spawn').Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(worker, todo), 1):
            if 'error' in rec:
                log(f'ERROR {rec}')
                continue
            with open(RESULTS, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            log(f'{i}/{len(todo)} {rec["task"]:8s} {rec["method"]:13s} K={rec["K"]} P={rec["population"]:<3d} '
                f'lr={rec["lr"]:.0e} dd={rec["dec_draws"]} div={rec["diversity"]} s={rec["seed"]} '
                f'steps={rec["steps_run"]:4d} tok={rec["final_tok_acc"]:.3f} exact={rec["final_exact_acc"]:.3f} '
                f'to99={rec["steps_to_99tok"]} {rec["wall_s"]:.0f}s  (elapsed {time.monotonic() - t0:.0f}s)')


def base(task, L=8, V=16, K=32, steps=2000):
    return dict(task=task, L=L, V=V, K=K, steps=steps, device='cpu', eval_every=25, batch=64, d=64,
                logit_scale=SCALE, chunk=64)


def loo(seed, lr, dd, tag):
    return dict(method='reinforce_loo', population=64, dec_draws=dd, tag=tag, seed=seed, lr=lr)


def phase_copy32(workers):
    cfgs = []
    for seed in (0, 1, 2):
        cfgs.append(dict(base('copy'), method='oracle', seed=seed, lr=3e-3))
        for lr in (1e-3, 3e-3):
            cfgs.append(dict(base('copy'), **loo(seed, lr, 0, '')))
            cfgs.append(dict(base('copy'), **loo(seed, lr, 8, 'pd')))
    run_batch(cfgs, workers)


def best_loo():
    recs = [r for r in load() if r['task'] == 'copy' and r['K'] == 32 and r['method'] == 'reinforce_loo']
    groups = {}
    for r in recs:
        groups.setdefault((r['lr'], r['dec_draws'], r['tag']), []).append(r)
    best = None
    for (lr, dd, tag), rs in groups.items():
        k = (statistics.median([r['steps_to_99tok'] or 10 ** 9 for r in rs]),
             -statistics.mean(r['final_tok_acc'] for r in rs))
        if best is None or k < best[0]:
            best = (k, dict(lr=lr, dec_draws=dd, tag=tag))
    return best[1]


def phase_tasks(workers):
    s = best_loo()
    log(f'best reinforce_loo copy setting: {s}')
    cfgs = []
    for task in ('sort', 'recall', 'compress'):
        b = base(task, steps=3000)
        if task == 'compress':
            b.update(K=8, V=16, L=8)
        for seed in (0, 1, 2):
            cfgs.append(dict(b, **loo(seed, s['lr'], s['dec_draws'], s['tag'])))
            cfgs.append(dict(b, method='oracle', seed=seed, lr=3e-3))
    run_batch(cfgs, workers)


def phase_copy16(workers):
    s = best_loo()
    cfgs = []
    b = base('copy', K=16)
    for seed in (0, 1, 2):
        for div in (0.0, 0.3):
            cfgs.append(dict(b, **loo(seed, s['lr'], s['dec_draws'], s['tag']), diversity=div))
        cfgs.append(dict(b, method='oracle', seed=seed, lr=3e-3))
    run_batch(cfgs, workers)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('copy32', 'tasks', 'copy16', 'all'), default='all')
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    log(f'=== extra phase={a.phase} workers={a.workers}')
    if a.phase in ('copy32', 'all'):
        phase_copy32(a.workers)
    if a.phase in ('tasks', 'all'):
        phase_tasks(a.workers)
    if a.phase in ('copy16', 'all'):
        phase_copy16(a.workers)
    log('=== extra done')
