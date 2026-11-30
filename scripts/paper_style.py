"""Average per-problem metrics the way the paper does (presto/scripts/dump_metric.py, op_if):
drop the first problem (GPU warm-up) and keep the next 180 problems.

Usage: python scripts/paper_style.py runs/<tag>.pkl [...]
"""

import pickle
import sys
from pathlib import Path

import numpy as np

for run in sys.argv[1:]:
    rows = [pickle.load(open(p, "rb")) for p in sorted(Path(run).glob("*.pkl"))]
    get = lambda k: np.array([float(r.get(k, 0.0)) for r in rows])
    for name, sl in (("all problems", slice(None)), ("paper rule [1:181]", slice(1, 181))):
        s = get("suc_rate")[sl]
        print(f"{Path(run).name:50s} {name:18s} n={len(s):3d}"
              f" | success {100 * s.mean():5.1f}%"
              f" | collision rate {100 * get('col_rate')[sl].mean():5.2f}%"
              f" | penetration {get('avg_pen_cost')[sl].mean():.4f} m"
              f" | time {(get('model_dt') + get('opt_dt'))[sl].mean():.3f} s")
