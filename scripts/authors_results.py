"""Print the authors' processed results (eval/proc_presto.pkl from the official Hugging Face dataset,
the file read by presto/scripts/plot_benchmark.py).

The pickle is loaded with an allow-list of numpy/pandas types only.

Usage: python scripts/authors_results.py <proc_presto.pkl> [domain]
  domain: 0.0 = Level 1, 1.0 = Level 2, 2.0 = Level 3, 3.0 = Level 4 (default: all)
"""

import pickle
import sys

import numpy as np
import pandas as pd

ALLOWED = {
    ("builtins", "slice"): slice,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
    ("pandas.core.series", "Series"): pd.Series,
    ("pandas.core.internals.managers", "SingleBlockManager"): pd.core.internals.managers.SingleBlockManager,
    ("pandas.core.indexes.base", "_new_Index"): pd.core.indexes.base._new_Index,
    ("pandas.core.indexes.numeric", "Int64Index"): pd.Index,  # removed in pandas 2; plain Index is equivalent here
}


class AllowListUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return ALLOWED[(module, name)]


def load(path):
    return AllowListUnpickler(open(path, "rb")).load()


if __name__ == "__main__":
    proc = load(sys.argv[1])
    domain = sys.argv[2] if len(sys.argv) > 2 else None
    for key in sorted(proc):
        if domain and not key.startswith(f"domain={domain},"):
            continue
        v = proc[key]
        print(f"{key}  method={v.get('method')}")
        for k in ("dt", "suc_rate", "col_rate", "avg_pen_cost"):
            print(f"  {k:12s}", np.round(np.asarray(v[k], dtype=float), 3).tolist())
