"""Run experiments and save one JSON file per (experiment, seed). Finished ones are skipped.

    python run.py                      # everything
    python run.py main static          # selected experiments
    python run.py --smoke              # quick check that everything works
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import yaml

from fusion.data import load_mnist
from fusion.experiments import EXPERIMENTS, Bench
from fusion.train import evaluate, geometry

# Most important experiments first, in case the session is cut off.
ORDER = ("main", "static", "unteach", "aux", "liar", "match", "width", "confirm", "ensemble",
         "split", "repair", "fit", "budget", "frozen", "forget", "order", "fashion", "modest",
         "modest_fashion")
# Experiments that use seeds not looked at before start above 0.
FIRST_SEED = {"confirm": 10, "ensemble": 10, "frozen": 10, "order": 10, "modest": 40,
              "modest_fashion": 10}


def load_config(path="config.yaml"):
    raw = yaml.safe_load(Path(path).read_text())
    return {**raw["model"], **raw["training"], **raw["sweeps"]}, raw["seeds"]


def run_one(name, seed, data, cfg, device):
    bench = Bench(data, cfg, seed, device)
    rows = []
    for arm, settings, net, extra in EXPERIMENTS[name](bench):
        extra = dict(extra)
        scored_on = extra.pop("data", data)          # `fashion` brings its own images
        row = {"experiment": name, "seed": seed, "arm": arm, **settings}
        for split in ("val", "test"):
            scores = evaluate(net.classify, scored_on[split], extra.get("shift", 0.0),
                              extra.get("first_half", (0, 1, 2, 3, 4)))
            row |= {f"{split}_{k}": v for k, v in scores.items()}
        if name == "main" and arm != "untrained":
            row |= geometry(net, bench.init, bench.teacher("A"), bench.teacher("B"))
        row["distill_loss"] = getattr(net, "final_loss", None)
        rows.append(row | extra)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", help=f"any of: {', '.join(EXPERIMENTS)}")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if unknown := set(args.experiments) - set(EXPERIMENTS):
        ap.error(f"unknown experiments: {unknown}")
    cfg, seeds = load_config()
    if args.smoke:
        cfg |= {"teacher_epochs": 1, "student_steps": 40, "long_steps": 40}
        seeds = dict.fromkeys(seeds, 2)
        args.out = "results_smoke"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name() if device == "cuda" else platform.processor() or "cpu"
    print(f"device: {name}, torch {torch.__version__}", flush=True)
    data = load_mnist(device=device)
    out = Path(args.out) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    for exp in args.experiments or ORDER:
        first = FIRST_SEED.get(exp, 0)
        for seed in range(first, first + seeds[exp]):
            path = out / f"{exp}_seed{seed}.json"
            if path.exists():
                continue
            t = time.time()
            rows = run_one(exp, seed, data, cfg, device)
            meta = {"device": name, "torch": torch.__version__,
                    "seconds": round(time.time() - t, 1), "config": cfg}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
            tmp.rename(path)
            print(f"{exp:8s} seed {seed}: {meta['seconds']:.0f}s", flush=True)
    print("all requested experiments are finished", flush=True)


if __name__ == "__main__":
    main()
