"""The first comparison. Phases (in order):
  copy32 : copy L=8 V=16 K=32, all methods x lr {1e-3, 3e-3} x seeds {0,1,2}; tau {0.5, 1} for the
           relaxations; dust P in {16, 64, 256} in two variants (clean decoder sigma=4; decoder also
           trained on 8 perturbed draws, sigma=2); oracle and frozen controls
  tasks  : sort, recall (K=32) and compress (V=16, K=8) with each method's best copy settings, 3 seeds
  copy16 : copy with K=V=16 (no slack: the codebook-collapse regime), diversity loss 0 vs 0.3, 3 seeds
Design decisions fixed by the probes in probes/*.jsonl (see results.md): logit_scale 6 for every arm.
Runs are distributed over a pool of worker processes on MPS; the parent appends records to
results.jsonl and progress to sweep.log. Re-running skips finished configurations.

python3 sweep.py --phase all --workers 4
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

RESULTS = os.path.join(HERE, 'results.jsonl')
LOG = os.path.join(HERE, 'sweep.log')
KEYS = ('task', 'method', 'K', 'V', 'L', 'population', 'seed', 'lr', 'tau', 'anneal', 'sigma', 'credit',
        'logit_scale', 'diversity', 'dec_draws', 'tag')
SCALE = 6.0


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def key_of(d):
    return tuple(d.get(k) for k in KEYS)


def load_results():
    if not os.path.exists(RESULTS):
        return []
    with open(RESULTS) as f:
        return [json.loads(l) for l in f if l.strip()]


def worker(kw):
    cfg = defaults(**kw, out=None, quiet=True)
    try:
        return run_one(cfg, log=lambda *_: None)
    except Exception as e:  # keep the pool alive; record the failure
        return dict(kw, error=repr(e))


def normalize(kw):
    rec = dict(kw)
    dust = kw['method'] == 'dust'
    rec.setdefault('population', 0)
    if not dust:
        rec['population'] = 0
    rec['sigma'] = kw.get('sigma', 1.0) if dust else None
    rec['dec_draws'] = kw.get('dec_draws', 0) if dust else 0
    rec.setdefault('tau', 1.0); rec.setdefault('anneal', 0.0); rec.setdefault('credit', 'task')
    rec.setdefault('logit_scale', SCALE); rec.setdefault('diversity', 0.0); rec.setdefault('tag', '')
    return rec


def run_batch(configs, workers):
    done = {key_of(r) for r in load_results()}
    todo = [kw for kw in configs if key_of(normalize(kw)) not in done]
    log(f'{len(todo)} runs to do ({len(configs) - len(todo)} already done)')
    if not todo:
        return
    t0 = time.monotonic()
    ctx = get_context('spawn')
    with ctx.Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(worker, todo), 1):
            if 'error' in rec:
                log(f'ERROR {rec}')
                continue
            with open(RESULTS, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            log(f'{i}/{len(todo)} {rec["task"]:8s} {rec["method"]:13s} K={rec["K"]} P={rec["population"]:<3d} '
                f'lr={rec["lr"]:.0e} tau={rec["tau"]:.2g} an={rec["anneal"]:.2g} sig={rec["sigma"]} '
                f'dd={rec["dec_draws"]} div={rec["diversity"]} s={rec["seed"]} steps={rec["steps_run"]:4d} '
                f'tok={rec["final_tok_acc"]:.3f} exact={rec["final_exact_acc"]:.3f} to99={rec["steps_to_99tok"]} '
                f'{rec["wall_s"]:.0f}s  (elapsed {time.monotonic() - t0:.0f}s)')


def base(task, L=8, V=16, K=32, steps=2000):
    return dict(task=task, L=L, V=V, K=K, steps=steps, device='mps', eval_every=25, batch=64, d=64,
                logit_scale=SCALE)


def method_variants(seed, lr, dust_pops=(16, 64, 256), taus=(0.5, 1.0)):
    v = []
    for tau in taus:
        v += [dict(method='soft', tau=tau), dict(method='ste', tau=tau), dict(method='gumbel', tau=tau)]
    v += [dict(method='soft', tau=1.0, anneal=0.1, tag='anneal'),
          dict(method='reinforce'), dict(method='reinforce_seq')]
    for P in dust_pops:
        v.append(dict(method='dust', population=P, sigma=4.0))                              # Dust-faithful
        v.append(dict(method='dust', population=P, sigma=2.0, dec_draws=8, tag='pd'))       # perturbed decoder
    return [dict(x, seed=seed, lr=lr) for x in v]


def phase_copy32(workers):
    cfgs = []
    for seed in (0, 1, 2):
        for lr in (1e-3, 3e-3):
            cfgs += [dict(base('copy'), **v) for v in method_variants(seed, lr)]
        cfgs.append(dict(base('copy'), method='oracle', seed=seed, lr=3e-3))
        cfgs.append(dict(base('copy'), method='frozen', seed=seed, lr=3e-3))
    run_batch(cfgs, workers)


def best_settings(task='copy', K=32):
    """Per (method, population, tag): the (lr, tau) with the best median steps_to_99 (then mean final acc)."""
    recs = [r for r in load_results() if r['task'] == task and r['K'] == K and r['diversity'] == 0]
    groups = {}
    for r in recs:
        groups.setdefault((r['method'], r['population'], r['tag'], r['lr'], r['tau'], r['anneal'], r['sigma'],
                           r['dec_draws']), []).append(r)
    best = {}
    for (m, P, tag, lr, tau, an, sig, dd), rs in groups.items():
        s99 = statistics.median([r['steps_to_99tok'] or 10 ** 9 for r in rs])
        acc = statistics.mean(r['final_tok_acc'] for r in rs)
        k = (m, P, tag)
        if k not in best or (s99, -acc) < best[k][0]:
            best[k] = ((s99, -acc), dict(lr=lr, tau=tau, anneal=an, sigma=sig, dec_draws=dd))
    return {k: v[1] for k, v in best.items()}


def with_best(b, m, P, tag, s, seed):
    kw = dict(b, method=m, seed=seed, lr=s['lr'], tau=s['tau'], anneal=s['anneal'], tag=tag)
    if m == 'dust':
        kw.update(population=P, sigma=s['sigma'], dec_draws=s['dec_draws'])
    return kw


def phase_tasks(workers, tasks=('sort', 'recall', 'compress')):
    best = best_settings('copy')
    log(f'best copy settings: {best}')
    cfgs = []
    for task in tasks:
        b = base(task, steps=3000)
        if task == 'compress':
            b.update(K=8, V=16, L=8)
        for seed in (0, 1, 2):
            for (m, P, tag), s in best.items():
                if m in ('oracle', 'frozen') or (m == 'dust' and P == 16):
                    continue
                cfgs.append(with_best(b, m, P, tag, s, seed))
            cfgs.append(dict(b, method='oracle', seed=seed, lr=3e-3))
            cfgs.append(dict(b, method='frozen', seed=seed, lr=3e-3))
    run_batch(cfgs, workers)


def phase_copy16(workers):
    best = best_settings('copy')
    cfgs = []
    b = base('copy', K=16)
    for seed in (0, 1, 2):
        for div in (0.0, 0.3):
            for (m, P, tag), s in best.items():
                if m in ('oracle', 'frozen', 'reinforce_seq') or (m == 'dust' and P != 64):
                    continue
                cfgs.append(dict(with_best(b, m, P, tag, s, seed), diversity=div))
        cfgs.append(dict(b, method='oracle', seed=seed, lr=3e-3))
    run_batch(cfgs, workers)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('copy32', 'tasks', 'copy16', 'all'), default='all')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--tasks', default='sort,recall,compress')
    a = p.parse_args()
    log(f'=== sweep phase={a.phase} workers={a.workers}')
    if a.phase in ('copy32', 'all'):
        phase_copy32(a.workers)
    if a.phase in ('tasks', 'all'):
        phase_tasks(a.workers, tuple(a.tasks.split(',')))
    if a.phase in ('copy16', 'all'):
        phase_copy16(a.workers)
    log('=== sweep done')
