# Reproducing PRESTO (ICRA 2025) on a laptop GPU

[한국어](README.ko.md)

I evaluated the public pretrained model of **PRESTO** on an RTX 4060 laptop GPU, compared the numbers with the authors' published results, and mapped the paper's ideas to the code.

- Paper: M. Seo, Y. Cho, Y. Sung, P. Stone, Y. Zhu, B. Kim, *PRESTO: Fast Motion Planning Using Diffusion Models Based on Key-Configuration Environment Representation*, ICRA 2025 ([arXiv 2409.16012](https://arxiv.org/abs/2409.16012))
- Official code: [kiwi-sherbet/PRESTO](https://github.com/kiwi-sherbet/PRESTO) · data and model: [dmp2023/presto-data](https://huggingface.co/datasets/dmp2023/presto-data)
- Scope: **evaluation only** with the released checkpoint `run-326`. I did not retrain.

## Result in one picture

![Level 2 success rate](results/level2_success.png)

| Level 2 (1 object per slot), 180 problems | Authors (`ours`) | Mine (RTX 4060 laptop) |
|---|---|---|
| **Success, diffusion + 8 optimization iterations** | **98.3%** | **98.3%** |
| Collision rate, after 8 iterations | 0.42% | 0.41% |
| Total time, after 8 iterations | 1.62 s (A5000) | 1.80 s |
| Success, diffusion only | 51.1% | 33.9%, 34.4% (2 runs) |
| Collision rate, diffusion only | 16.3% | 16.7%, 16.9% |
| Penetration depth, diffusion only | 0.027 m | 0.049 m, 0.052 m |

Authors' numbers come from `eval/proc_presto.pkl` in the official dataset (the file `plot_benchmark.py` reads). Both columns use the authors' aggregation: skip the first problem (GPU warm-up) and average the next 180. Raw numbers are in [results/level2_summary.csv](results/level2_summary.csv).

## What I take from it

1. **The main claim reproduces.** Seeding cuRobo trajectory optimization with diffusion drafts reaches 98.3% success in 8 iterations. In the authors' file, the same 8 iterations without a learned seed (TrajOpt) reach 68.9%.
2. **The diffusion-only number is lower than reported.** The fraction of colliding waypoints matches (about 16-17%), but fewer drafts are completely collision-free and they penetrate deeper. The 8 optimization iterations absorb this gap.
3. **A good seed does not need to be perfect.** It needs to be a good starting point for the optimizer.

## Questions I could not settle

| | Paper | Code / data |
|---|---|---|
| Number of key configurations | 1025 | 1038 (+ 128-d start and goal embeddings = 1294-d condition) |
| Training loss | diffusion 1.0 + collision 0.05 + smoothness 0.005 | same, plus an end-effector position loss with weight 0.1 (`scripts/train.py:329`) |
| Key-configuration selection (Algorithm 1) | described | not in the repository; labels come precomputed |

- Is the released `run-326` the same checkpoint as `ours` in the paper's figures? The authors' file also contains close variants (`ours_prim` 53.9%, `ours_iter` 57.8%, `ours_nocost` 41.7% diffusion-only success).
- How does the extra end-effector loss affect diffusion-only quality?

## How the paper maps to the code

Full map with line numbers (Korean): [docs/code-map.ko.md](docs/code-map.ko.md)

| Idea | Where |
|---|---|
| Key-configuration environment representation | `presto/src/presto/data/presto_shelf.py:425` (binarize), `:435` (append start/goal) |
| Planning costs in training | `presto/scripts/train.py:297` (collision), `:323` (smoothness), `:353` (sum) |
| Diffusion draft → cuRobo TrajOpt | `presto/src/presto/diffusion/presto_pipeline.py:1087` (endpoint constraint), `:1157` (`solve_batch_env(seed_traj=...)`) |
| Success metric | `presto_pipeline.py:1218`: a problem succeeds if at least 1 of 4 drafts has no colliding waypoint (out of 256) |

## Setup notes

Tested on Ubuntu 22.04, RTX 4060 Laptop 8GB, driver 580, CUDA 12.8 toolkit, Python 3.9.25. The official `requirements.txt` did not install as-is. What I changed (no PRESTO source changes):

| Problem | Fix |
|---|---|
| Installing other packages upgraded torch to 2.8 | pin with [constraints.txt](constraints.txt) (`torch==2.1.2+cu121`, `numpy<2`, `setuptools<70`) |
| cuRobo build failed: no `pkg_resources` in new setuptools | `setuptools<70` |
| `hydra` / `pickle` in requirements | install `hydra-core`; `pickle` is stdlib; also needs `tensorboard` |
| No prebuilt pytorch3d 0.7.6 wheel | build from source with `TORCH_CUDA_ARCH_LIST=8.9` |
| `importlib.resources.path` fails on a directory (Python 3.9.25) | set `PRESTO_CFG_PATH` (supported by the code) |

I downloaded only `run-326/` and `presto_cabinet_eval/` (about 0.4 GB), not the full 14.2 GB.

## Reproduce

```bash
# next to a working PRESTO clone at ../PRESTO
PYTHON=/path/to/presto/venv/bin/python bash scripts/run_eval.sh obj-1-1 256 0   # diffusion only
PYTHON=/path/to/presto/venv/bin/python bash scripts/run_eval.sh obj-1-1 256 8   # + 8 optimization iterations
python scripts/paper_style.py runs/<tag>.pkl                                     # authors' aggregation
python scripts/authors_results.py proc_presto.pkl 1.0                            # authors' Level 2 numbers
```

## Limitations

- Level 2 only. I did not run Level 4 (3-4 objects per slot), where the paper reports its largest gains.
- Diffusion-only: 3 runs (per-problem files kept for 2). With optimization: 1 run.
- Timing was measured on a laptop GPU shared with other jobs. Diffusion-only time varied from 0.24 to 0.95 s between runs, so treat timings as rough.
- No Bi-RRT baseline, no retraining.

## Why I did this

My research plan builds a learned reaction layer on top of cuMotion (cuRobo-based trajectory optimization) for a real manipulator. PRESTO puts learning **before** the same optimizer, as a seed generator. My plan puts it **after**, reacting during execution. The `seed_traj` argument at `presto_pipeline.py:1157` is where the two ideas meet.

> **LLM use:** I used Claude (an LLM) to fix the installation, write the evaluation scripts, run the evaluations on my laptop, and locate code. Every number in this README was checked against the result files.
