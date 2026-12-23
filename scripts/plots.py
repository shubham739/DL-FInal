"""Turn saved results into figures/, results/all_runs.csv and results/summary.md."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BLUE, ORANGE, GREEN, INK, GREY = "#1f5fbf", "#d9730d", "#2b8a5b", "#1b2430", "#a9b2bd"
STYLE = {"fusion": ("Fusion via static", BLUE, "o"),
         "student_of_average": ("Student of averaged network", GREEN, "s"),
         "weight_average": ("Average all weights", ORANGE, "^"),
         "body_average": ("Average inner layers only", GREY, "v")}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.edgecolor": GREY, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(folder):
    rows, paths = [], []
    for f in sorted(Path(folder, "runs").glob("*_seed*.json")):
        for r in json.loads(f.read_text())["rows"]:
            for p in r.pop("path", []):
                paths.append({"seed": r["seed"], **p})
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(paths)


def ci(v):
    """Half-width of the 95% t-interval over seeds."""
    v = np.asarray(v, float)
    return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def paired(df, a, b, col="test_acc", key="arm"):
    """Mean and 95% CI of a - b, matched by seed, in percentage points."""
    t = df.pivot_table(index="seed", columns=key, values=col)
    d = 100 * (t[a] - t[b]).dropna()
    return d.mean(), ci(d), int((d > 0).sum()), len(d)


def lines(ax, df, x, arms, col="test_acc", positions=None):
    for arm in arms:
        label, color, marker = STYLE[arm]
        g = df[df.arm == arm].groupby(x)[col]
        xs = positions or list(g.groups)
        ax.errorbar(xs, 100 * g.mean(), yerr=[100 * ci(v) for _, v in g], label=label,
                    color=color, marker=marker, ms=5, lw=1.8, capsize=2)


def bars(ax, df, order, labels, key="arm", highlight="fusion", col="test_acc"):
    for i, name in enumerate(order):
        v = 100 * df[df[key] == name][col].to_numpy()
        ax.barh(-i, v.mean(), height=.65, color=BLUE if name == highlight else "#c9d0d8")
        ax.scatter(v, np.full(len(v), -i), s=16, color=INK, edgecolor="white", lw=.5, zorder=3)
        ax.text(max(v.max(), v.mean()) + 1.5, -i, f"{v.mean():.1f}", va="center")
    ax.set_yticks([-i for i in range(len(order))], labels)
    ax.set_xlim(0, 109)
    ax.set_xlabel("Test accuracy on all ten digits (%)")


def fig_main(df, paths, out):
    d = df[df.experiment == "main"]
    names = {"teacher_full": "Teacher, all digits",
             "student_full": "Student of that teacher, static",
             "weight_average": "Average all weights of A and B",
             "body_average": "Average inner layers only",
             "fusion_real_digits": "Student of A + B, unlabelled digits",
             "student_of_average": "Student of averaged network, static",
             "fusion": "Student of A + B, static", "teacher_a": "Teacher A (0–4)",
             "teacher_b": "Teacher B (5–9)",
             "fusion_other_start": "Student of A + B, other start",
             "untrained": "Untrained network"}
    fig, ax = plt.subplots(figsize=(7, 4.1))
    bars(ax, d, list(names), list(names.values()))
    fig.savefig(out / "main.png")

    fig, (l, r) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    m = paths.groupby("step").mean(numeric_only=True)
    for _, g in paths.groupby("seed"):
        l.plot(g.coef_a, g.coef_b, color=BLUE, alpha=.18, lw=1)
    l.plot(m.coef_a, m.coef_b, color=BLUE, marker="o", ms=4, lw=2)
    for x, y, t in ((0, 0, "Start"), (1, 0, "Teacher A"), (0, 1, "Teacher B"), (.5, .5, "Average")):
        l.scatter([x], [y], color=ORANGE if t == "Average" else INK, zorder=4)
        l.annotate(t, (x, y), xytext=(9, -11 if t in ("Average", "Start") else 5),
                   textcoords="offset points")
    l.set(xlabel="Movement along teacher A", ylabel="Movement along teacher B",
          xlim=(-.1, 1.3), ylim=(-.1, 1.15), title="Student's path in the A–B plane")
    s = m.index.to_numpy()
    r.plot(s, 100 * m.val_acc, color=BLUE, marker="o", ms=4, label="Validation accuracy")
    r.plot(s, 100 * m.outside_plane, color=ORANGE, marker="s", ms=4,
           label="Share of movement outside the plane")
    r.set(xlabel="Student training step", ylabel="%", ylim=(0, 105), title="Learning on static")
    r.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "path.png")


def fig_sweeps(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, exp, x, title in ((axes[0], "aux", "n_aux", "Meaningless outputs"),
                              (axes[1], "width", "width", "Network width")):
        d = df[df.experiment == exp]
        if len(d):
            lines(ax, d, x, STYLE)
            ax.set_xscale("log")
            ticks = sorted(d[x].unique())
            ax.set_xticks(ticks, [f"{int(t)}" for t in ticks])
            ax.minorticks_off()
        ax.set_xlabel(title)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_ylim(0, 103)
    axes[1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, .5))
    fig.tight_layout()
    fig.savefig(out / "sweeps.png")


def fig_static(df, out):
    names = {"uniform": "Uniform (default)", "gaussian": "Gaussian", "blurry": "Blurry",
             "strokes": "Random strokes", "disagree": "Where teachers disagree"}
    fig, ax = plt.subplots(figsize=(6, 2.5))
    bars(ax, df[df.experiment == "static"], list(names), list(names.values()), "kind", "uniform")
    fig.savefig(out / "static.png")


def fig_failures(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    lines(axes[0], df[df.experiment == "liar"], "share",
          ("fusion", "weight_average", "body_average"), "test_eights_called_3")
    axes[0].set(xlabel="Weight given to the lying teacher", ylabel="8s called 3 (%)",
                title="One teacher lies")
    d = df[df.experiment == "unteach"]
    for ax, task, title in ((axes[1], "teach", "Add 5–9 to teacher A"),
                            (axes[2], "unteach", "Remove 5–9 from full teacher")):
        for arm, color, marker in (("static", BLUE, "o"), ("weights", ORANGE, "^"),
                                   ("weights_body", GREY, "v")):
            for col, ls in (("test_acc_5_9", "-"), ("test_acc_0_4", ":")):
                g = d[(d.task == task) & (d.arm == arm)].groupby("alpha")[col]
                ax.errorbar(list(g.groups), 100 * g.mean(), yerr=[100 * ci(v) for _, v in g],
                            color=color, ls=ls, marker=marker, ms=5, lw=1.8, capsize=2)
        ax.set(xlabel="Strength", ylabel="Test accuracy (%)", title=title)
    for ax in axes:
        ax.set_ylim(-3, 103)
    style = [plt.Line2D([], [], color=c, marker=m, lw=1.8, label=n) for n, c, m in (
        ("Via static", BLUE, "o"), ("Editing all weights", ORANGE, "^"),
        ("Editing inner layers only", GREY, "v"))]
    style += [plt.Line2D([], [], color=INK, ls=ls, lw=1.5, label=n)
              for n, ls in (("digits 5–9", "-"), ("digits 0–4", ":"))]
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.legend(handles=style, frameon=False, ncols=5, loc="lower center", fontsize=9.5)
    fig.savefig(out / "failures.png")


def fig_confirm(df, out):
    """Fusion against each alternative on 30 fresh seeds: one dot per seed."""
    d = df[df.experiment == "confirm"]
    fig, ax = plt.subplots(figsize=(6.2, 2.1))
    names = {"weight_average": "Average all weights", "body_average": "Average inner layers only",
             "student_of_average": "Student of averaged network"}
    t = 100 * d.pivot(index="seed", columns="arm", values="test_acc")
    for i, (arm, label) in enumerate(names.items()):
        gap = t.fusion - t[arm]
        jitter = np.random.default_rng(0).uniform(-.17, .17, len(gap))
        ax.scatter(gap, -i + jitter, s=14, color=GREY, lw=0)
        ax.errorbar(gap.mean(), -i, xerr=ci(gap), color=BLUE, marker="o", ms=6, lw=2.2, capsize=3)
        ax.text(1.01, -i, f"{gap.mean():+.1f} ± {ci(gap):.1f}", va="center",
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([0, -1, -2], names.values())
    ax.set_ylim(-2.5, .5)
    ax.set_xlabel("Fusion's test accuracy minus the alternative's (points)")
    fig.savefig(out / "confirm.png")


def fig_lookalikes(df, out):
    fig, (l, r) = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    c = np.array(df[(df.experiment == "confirm") & (df.arm == "fusion")].confusion.tolist()).sum(0)
    rate = 100 * c / c.sum(1, keepdims=True)
    off = np.where(np.eye(10, dtype=bool), np.nan, rate)
    im = l.imshow(off, cmap="Blues", vmin=0)
    for i in range(10):
        for j in range(10):
            if i != j and rate[i, j] >= 3:
                dark = rate[i, j] > np.nanmax(off) * .55
                l.text(j, i, f"{rate[i, j]:.0f}", ha="center", va="center", fontsize=8,
                       color="white" if dark else INK)
    l.axhline(4.5, color=ORANGE, lw=1.5)
    l.axvline(4.5, color=ORANGE, lw=1.5)
    l.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
          title="Fusion's mistakes (% of each digit)")
    l.tick_params(length=0)
    names = {"apart": "0–4 / 5–9", "even_odd": "even / odd", "together": "3 4 5 8 9 / rest"}
    d = df[df.experiment == "split"]
    for k, (arm, label, color) in enumerate((("weight_average", "Average all weights", ORANGE),
                                             ("fusion", "Fusion via static", BLUE))):
        for i, name in enumerate(names):
            v = 100 * d[(d.arm == arm) & (d.split == name)].test_acc.to_numpy()
            x = i + (k - .5) * .38
            r.bar(x, v.mean(), width=.36, color=color, label=label if i == 0 else None, alpha=.85)
            r.scatter(np.full(len(v), x), v, s=11, color=INK, edgecolor="white", lw=.4, zorder=3)
            r.text(x, max(v) + 2, f"{v.mean():.1f}", ha="center", fontsize=9)
    r.set_xticks(range(3), names.values())
    r.set(ylim=(0, 112), ylabel="Test accuracy (%)", title="Which digits each teacher learned")
    r.legend(frameon=False, fontsize=9, loc="lower center", ncols=2, bbox_to_anchor=(.5, -.32))
    fig.tight_layout()
    fig.savefig(out / "lookalikes.png")


def fig_modest(df, out):
    """Accuracy when teachers also see a share of the other half, labelled only "not mine"."""
    kinds = {"default": "usual", "0.0": "0", "0.01": "1", "0.1": "10", "1.0": "100"}
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.7), sharey=True)
    for ax, exp, title in ((axes[0], "modest", "MNIST"),
                           (axes[1], "modest_fashion", "Fashion-MNIST")):
        d = df[df.experiment == exp]
        for arm, label, color, marker, dx in (
                ("ensemble_initial_head", "Ensemble, initial digit layer", GREEN, "s", -.08),
                ("fusion", "Fusion via static", BLUE, "o", 0),
                ("weight_average", "Average all weights", ORANGE, "^", .08)):
            v = [100 * d[(d.arm == arm) & (d.teachers == k)].test_acc for k in kinds]
            ax.errorbar([i + dx for i in range(len(v))], [x.mean() for x in v],
                        yerr=[ci(x) for x in v], color=color, marker=marker, ms=5, lw=1.8,
                        capsize=2, label=label)
        ax.set_xticks(range(len(kinds)), kinds.values())
        ax.set(title=title, xlabel="Foreign images shown (%)", ylim=(45, 100))
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, .5))
    fig.tight_layout()
    fig.savefig(out / "modest.png")


def fig_breakdown(df, out):
    """Where accuracy is lost between one full teacher and the fused student."""
    get = {**{a: df[(df.experiment == "ensemble") & (df.arm == a)].test_acc
              for a in ("ensemble_own_heads", "ensemble_initial_head")},
           "teacher_full": df[(df.experiment == "order") & (df.arm == "teacher_full")].test_acc,
           "fusion": df[(df.experiment == "confirm") & (df.arm == "fusion")].test_acc}
    steps = [("teacher_full", "One teacher, all digits", ""),
             ("ensemble_own_heads", "Ensemble of A and B", "knowledge split in two"),
             ("ensemble_initial_head", "Ensemble, initial digit layer", "digit layer not trained"),
             ("fusion", "Fused student (static only)", "imperfect imitation")]
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    before = None
    for i, (arm, label, why) in enumerate(steps):
        v = 100 * get[arm].mean()
        ax.barh(-i, v, height=.62, color=BLUE if arm == "fusion" else "#c9d0d8")
        ax.text(v - 1, -i, f"{v:.1f}", va="center", ha="right", weight="bold",
                color="white" if arm == "fusion" else INK)
        if before:
            ax.barh(-i, before - v, left=v, height=.62, color="#f3c9a0")
            ax.text(before + 1, -i, f"−{before - v:.1f}  {why}", va="center", color="#9a4f05")
        before = v
    ax.set_yticks([-i for i in range(4)], [s[1] for s in steps])
    ax.set(xlim=(50, 122), xlabel="Test accuracy (%), axis starts at 50")
    ax.set_xticks(range(50, 101, 10))
    ax.spines.bottom.set_bounds(50, 100)
    fig.savefig(out / "breakdown.png")


def summary(df, path):
    text = ["# Results on the test set\n", "Mean ± 95% interval over seeds, in %.\n"]
    settings = {"main": [], "aux": ["n_aux"], "width": ["width"], "liar": ["share"],
                "static": ["kind"], "unteach": ["task", "alpha"], "match": ["shared"],
                "confirm": [], "ensemble": [], "split": ["split"], "repair": ["repair"],
                "budget": ["width", "steps"], "fit": [], "order": [],
                "frozen": ["n_aux", "freeze_aux"], "forget": ["n_aux", "freeze_aux"],
                "fashion": ["n_aux", "freeze_aux"],
                "modest": ["teachers"], "modest_fashion": ["teachers"]}
    cols = ["test_acc", "test_acc_0_4", "test_acc_5_9", "test_acc_half_given"]
    for exp, keys in settings.items():
        d = df[df.experiment == exp]
        if d.empty:
            continue
        use = cols + (["test_eights_called_3", "test_eights_called_8"] if exp == "liar" else [])
        if exp == "fit":
            use = ["test_acc", "test_acc_5_9", "fit_static", "fit_digits"]
        if exp == "forget":
            use = cols + ["fit_digits", "fit_digit_outputs"]
        text += [f"\n## {exp} ({d.seed.nunique()} seeds)\n",
                 "| " + " | ".join(["arm", *keys, *(c.removeprefix("test_") for c in use)]) + " |",
                 "|" + "---|" * (1 + len(keys) + len(use))]
        for k, g in d.groupby(["arm", *keys], sort=False, dropna=False):
            cells = [f"{100 * g[c].mean():.1f} ± {100 * ci(g[c]):.1f}" for c in use]
            text.append("| " + " | ".join([*map(str, k), *cells]) + " |")
    text.append("\n## Paired differences in test accuracy (percentage points)\n")
    m, st = df[df.experiment == "main"], df[df.experiment == "static"]
    pairs = [(m, "arm", "weight_average", "body_average"),
             (m, "arm", "body_average", "student_of_average"),
             (m, "arm", "fusion", "student_of_average"), (m, "arm", "fusion", "weight_average"),
             (m, "arm", "fusion", "body_average"),
             (m, "arm", "fusion_real_digits", "fusion")]
    pairs += [(st, "kind", k, "uniform") for k in ("gaussian", "blurry", "strokes", "disagree")]
    new, sp = df[df.experiment == "confirm"], df[df.experiment == "split"]
    pairs += [(new, "arm", "fusion", x) for x in ("weight_average", "body_average",
                                                  "student_of_average")]
    fused = sp[sp.arm == "fusion"] if len(sp) else sp
    pairs += [(fused, "split", "together", "apart"), (fused, "split", "even_odd", "apart")]
    for d, key, a, b in pairs:
        if len(d):
            mean, half, wins, n = paired(d, a, b, key=key)
            text.append(f"- [{d.experiment.iloc[0]}] {a} − {b}: {mean:+.1f} ± {half:.1f} "
                        f"(higher in {wins} of {n} seeds)")
    path.write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    df, paths = load(args.results)
    out = Path(args.figures)
    out.mkdir(exist_ok=True)
    done = set(df.experiment)
    if "main" in done:
        fig_main(df, paths, out)
    if done & {"aux", "width"}:
        fig_sweeps(df, out)
    for name, draw in (("confirm", fig_confirm), ("order", fig_breakdown), ("modest", fig_modest),
                       ("split", fig_lookalikes), ("static", fig_static)):
        if name in done:
            draw(df, out)
    if {"liar", "unteach"} <= done:
        fig_failures(df, out)
    table = df.drop(columns=["confusion", "first_half"], errors="ignore")
    table.to_csv(Path(args.results) / "all_runs.csv", index=False)
    summary(df, Path(args.results) / "summary.md")
    print(f"{len(df)} rows from {sorted(done)}; wrote {out}/ and {args.results}/summary.md")
