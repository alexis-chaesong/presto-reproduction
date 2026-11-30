"""Build results/level2_summary.csv and results/level2_success.png from my runs and the authors' proc file.

Usage: python scripts/make_summary.py <proc_presto.pkl> <diffusion-only run> [<diffusion-only run> ...] --opt8 <run>
Each run is a runs/<tag>.pkl directory written by scripts/run_eval.sh.
"""

import csv
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from authors_results import load

DOMAIN = "1.0"  # Level 2 (obj-1-1)
AUTHOR_METHODS = {"trajopt": "TrajOpt (no seed)", "sd": "SceneDiffuser", "mpd_guide": "MPD", "ours": "PRESTO (authors)"}


def paper_mean(run: Path, key: str) -> float:
    # Same aggregation as presto/scripts/dump_metric.py: skip index 0, keep the next 180 problems.
    rows = [pickle.load(open(p, "rb")) for p in sorted(run.glob("*.pkl"))][1:181]
    return float(np.mean([float(r.get(key, 0.0)) for r in rows]))


def main() -> None:
    args = sys.argv[1:]
    proc_path, rest = Path(args[0]), args[1:]
    opt8 = Path(rest[rest.index("--opt8") + 1])
    diff_runs = [Path(a) for a in rest[:rest.index("--opt8")]]

    proc = load(proc_path)
    rows = []
    for v in (proc[k] for k in sorted(proc) if k.startswith(f"domain={DOMAIN},")):
        if v["method"] in AUTHOR_METHODS:
            rows.append({"source": "authors", "method": AUTHOR_METHODS[v["method"]], "run": "",
                         "success_diffusion_only": float(v["suc_rate"][0]),
                         "success_opt8": float(v["suc_rate"][8]),
                         "collision_rate_diffusion_only": float(v["col_rate"][0]),
                         "penetration_m_diffusion_only": float(v["avg_pen_cost"][0])})
    for i, run in enumerate(diff_runs, 1):
        rows.append({"source": "mine", "method": "PRESTO (mine, RTX 4060)", "run": i,
                     "success_diffusion_only": paper_mean(run, "suc_rate"),
                     "success_opt8": paper_mean(opt8, "suc_rate") if i == 1 else "",
                     "collision_rate_diffusion_only": paper_mean(run, "col_rate"),
                     "penetration_m_diffusion_only": paper_mean(run, "avg_pen_cost")})

    out = Path(__file__).resolve().parents[1] / "results"
    with open(out / "level2_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # Bar chart: success rate after 0 vs. 8 trajectory-optimization iterations
    order = ["TrajOpt (no seed)", "SceneDiffuser", "MPD", "PRESTO (authors)", "PRESTO (mine, RTX 4060)"]
    mine = [r for r in rows if r["source"] == "mine"]
    vals = {r["method"]: (r["success_diffusion_only"], r["success_opt8"]) for r in rows if r["source"] == "authors"}
    vals["PRESTO (mine, RTX 4060)"] = (float(np.mean([r["success_diffusion_only"] for r in mine])),
                                       mine[0]["success_opt8"])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    b1 = ax.bar(x - 0.2, [100 * vals[m][0] for m in order], 0.38, label="0 opt iters (initial trajectory: diffusion draft, or none for TrajOpt)", color="#9ab8d8")
    b2 = ax.bar(x + 0.2, [100 * vals[m][1] for m in order], 0.38, label="8 trajectory-optimization iters", color="#1f5fa8")
    ax.bar_label(b1, fmt="%.1f", fontsize=8)
    ax.bar_label(b2, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [m.replace(" (", "\n(") for m in order], fontsize=8)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"Level 2 (1 object per slot), 180 problems. Mine = mean of {len(mine)} diffusion-only runs")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "level2_success.png", dpi=150)
    print(f"wrote {out / 'level2_summary.csv'} and {out / 'level2_success.png'}")


if __name__ == "__main__":
    main()
