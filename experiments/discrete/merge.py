"""Fold results_extra.jsonl (CPU runs: reinforce_loo + corrected oracle controls) into results.jsonl.

The oracle rows written by sweep.py before the evaluate() fix were scored with the encoder's argmax codes
instead of the oracle codes (hence <10% token accuracy); they are dropped and replaced by the re-runs.
Idempotent: rows are keyed by sweep.KEYS, re-runs win.

python3 merge.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep import key_of  # noqa: E402

MAIN, EXTRA = os.path.join(HERE, 'results.jsonl'), os.path.join(HERE, 'results_extra.jsonl')


def load(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


main, extra = load(MAIN), load(EXTRA)
bad = [r for r in main if r['method'] == 'oracle' and r['task'] == 'copy' and r['K'] == 32 and r['final_tok_acc'] < 0.5]  # pre-fix copy rows only (recall oracle is legitimately < 0.5)
keep = [r for r in main if r not in bad]
have = {key_of(r) for r in keep}
new = [r for r in extra if key_of(r) not in have]
with open(MAIN, 'w') as f:
    for r in keep + new:
        f.write(json.dumps(r) + '\n')
print(f'dropped {len(bad)} broken oracle rows, added {len(new)} extra rows, total {len(keep) + len(new)}')
