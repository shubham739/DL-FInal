"""Choose default settings on the validation set, with seeds never used in the report."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion.data import load_mnist  # noqa: E402
from fusion.experiments import Bench  # noqa: E402
from fusion.train import evaluate  # noqa: E402
from run import load_config  # noqa: E402

GRID = [dict(student_steps=s, lr=lr) for s in (1500, 3000, 6000) for lr in (3e-4, 1e-3, 3e-3)]

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, (cfg, _) = load_mnist(device=device), load_config()
    rows = []
    for seed in (100, 101):
        bench = Bench(data, cfg, seed, device)
        bench.teacher("A"), bench.teacher("B")          # teachers keep the default settings
        for g in GRID:
            bench.cfg = cfg | g
            acc = evaluate(bench.fusion().classify, data["val"])["acc"]
            rows.append({"seed": seed, **g, "val_acc": acc})
            print(rows[-1], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/tuning.json").write_text(json.dumps(rows, indent=1))
