# Reproducing the experiments

```bash
uv sync
uv run python run.py NAME --out rerun      # one or more names from the table below
uv run python run.py --out rerun           # everything
uv run python scripts/plots.py --results rerun --figures rerun/figures
```

`run.py` writes one JSON file per experiment and seed to `rerun/runs/` and skips files that exist,
so an interrupted run continues where it stopped. A GPU is used when available.

## Recorded runs

| Name | Seeds | Hardware | PyTorch | Minutes |
|---|---|---|---|---:|
| `main` | 0–9 | Colab T4 GPU | 2.14.1 | 6 |
| `static` | 0–9 | Colab T4 GPU | 2.14.1 | 7 |
| `unteach` | 0–4 | Colab T4 GPU | 2.14.1 | 4 |
| `aux` | 0–4 | Colab T4 GPU | 2.14.1 | 6 |
| `liar` | 0–4 | Colab T4 GPU | 2.14.1 | 3 |
| `match` | 0–4 | Colab T4 GPU | 2.14.1 | 4 |
| `width` | 0–4 | Colab T4 GPU | 2.14.1 | 6 |
| `confirm` | 10–39 | CPU, 1 thread | 2.16.0 | 25 |
| `ensemble` | 10–39 | CPU, 1 thread | 2.16.0 | 4 |
| `split` | 0–9 | CPU, 1 thread | 2.16.0 | 22 |
| `repair` | 0–9 | CPU, 1 thread | 2.16.0 | 11 |
| `fit` | 0–4 | CPU, 1 thread | 2.16.0 | 19 |
| `budget` | 0–3 | CPU, 1 thread | 2.16.0 | 79 |
| `frozen` | 10–39 | CPU, 1 thread | 2.16.0 | 44 |
| `forget` | 0–4 | CPU, 1 thread | 2.16.0 | 12 |
| `order` | 10–39 | CPU, 1 thread | 2.16.0 | 4 |
| `fashion` | 0–9 | CPU, 1 thread | 2.16.0 | 20 |
| `modest` | 40–49 | CPU, 1 thread | 2.16.0 | 22 |
| `modest_fashion` | 10–19 | CPU, 1 thread | 2.16.0 | 22 |

Minutes are compute time summed over seeds. CPU seeds ran in parallel, one thread each, so the
wall time was shorter. For `modest` and `modest_fashion`, the time excludes the share 0.0 control, which was
added to the same files afterwards. Exact hashes are in
[results/manifest.json](../results/manifest.json).

Seeds from 10 on had not been used when `confirm` ran. `ensemble`, `frozen` and `order` reuse them
on purpose, so that they can be paired with `confirm`. `modest` uses seeds 40–49, which no other experiment
uses, and `modest_fashion` uses seeds 10–19, which were new for Fashion-MNIST.

## Settings

The defaults were chosen on validation data with seeds 100 and 101, which are never reported:

```bash
uv run python scripts/tune.py              # overwrites results/tuning.json
```

The chosen setting (3,000 steps, learning rate 0.001) reached 80.9% on average. The best one in the grid
reached 81.6% with twice as many steps and a learning rate of 0.0003.

## Report

```bash
uv run python scripts/plots.py             # figures/, results/summary.md, results/all_runs.csv
uv run python scripts/make_numbers.py      # report/numbers.tex
uv run python scripts/verify.py            # checks that everything agrees
cd report && pdflatex report.tex && pdflatex report.tex
```

After adding or repeating results in `results/runs/`, record them with
`uv run python scripts/verify.py --write`. `figures/setup.png` is an illustration that no script
generates.

## Limits of exact reproduction

Random draws differ between CPU and GPU, so the same seed gives different networks on each. Repeating a
seed on the same kind of hardware and PyTorch version should agree closely.
