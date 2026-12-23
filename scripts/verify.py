"""Check that the saved results are complete, unchanged and consistent with the report.

    python scripts/verify.py           # check; exits with an error if anything is off
    python scripts/verify.py --write   # record a new manifest after adding results
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run import FIRST_SEED, ORDER, load_config  # noqa: E402
from scripts.plots import load, summary  # noqa: E402

MANIFEST = ROOT / "results" / "manifest.json"
CORE = ("width", "n_aux", "lr", "batch", "teacher_epochs", "student_steps")


def build_manifest():
    """One entry per experiment: seeds, hardware, PyTorch versions, time and file hashes."""
    runs = defaultdict(list)
    for path in sorted((ROOT / "results" / "runs").glob("*_seed*.json")):
        exp, seed = path.stem.rsplit("_seed", 1)
        runs[exp].append((int(seed), path))
    out = {}
    for exp in sorted(runs):
        files = sorted(runs[exp])
        metas = [json.loads(p.read_text())["meta"] for _, p in files]
        out[exp] = {"seeds": [s for s, _ in files],
                    "devices": sorted({m["device"] for m in metas}),
                    "torch": sorted({m["torch"] for m in metas}),
                    "seconds": round(sum(m["seconds"] for m in metas), 1),
                    "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for _, p in files}}
    return out


def checks():
    cfg, seeds = load_config(ROOT / "config.yaml")
    found = build_manifest()
    yield "files match results/manifest.json", (
        MANIFEST.exists() and json.loads(MANIFEST.read_text()) == found)
    yield "every configured seed of every experiment is present", (
        set(found) == set(ORDER) and all(
            found[e]["seeds"] == list(range(FIRST_SEED.get(e, 0), FIRST_SEED.get(e, 0) + seeds[e]))
            for e in ORDER))
    metas = [json.loads(p.read_text())["meta"]["config"]
             for p in (ROOT / "results" / "runs").glob("*.json")]
    yield "all runs used the settings in config.yaml", all(
        m[k] == cfg[k] for m in metas for k in CORE)
    with tempfile.TemporaryDirectory() as tmp:
        df, _ = load(ROOT / "results")
        summary(df, Path(tmp, "summary.md"))
        yield "results/summary.md is up to date", (
            Path(tmp, "summary.md").read_text() == (ROOT / "results/summary.md").read_text())
        subprocess.run([sys.executable, ROOT / "scripts/make_numbers.py", Path(tmp, "n.tex")],
                       check=True, stdout=subprocess.DEVNULL)
        yield "the numbers in the report are up to date", (
            Path(tmp, "n.tex").read_text() == (ROOT / "report/numbers.tex").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="record a new manifest first")
    if ap.parse_args().write:
        MANIFEST.write_text(json.dumps(build_manifest(), indent=1) + "\n")
    results = list(checks())
    for name, ok in results:
        print("ok  " if ok else "FAIL", name)
    sys.exit(not all(ok for _, ok in results))
