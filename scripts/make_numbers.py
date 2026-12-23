"""Write report/numbers.tex so that every number in the report comes from results/."""
import sys
from pathlib import Path

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.plots import ci, load  # noqa: E402

df, paths = load(ROOT / "results")
out = {}


def pick(exp, arm, **where):
    d = df[(df.experiment == exp) & (df.arm == arm)]
    for k, v in where.items():
        d = d[d[k] == v]
    assert len(d), (exp, arm, where)
    return d.set_index("seed")


def put(name, exp, arm, col="test_acc", scale=100, digits=1, **where):
    v = scale * pick(exp, arm, **where)[col]
    out[name] = f"{v.mean():.{digits}f}"
    out[name + "CI"] = f"{v.mean():.{digits}f} \\pm {ci(v):.{digits}f}"


def diff(name, a, b):
    d = 100 * (a.test_acc - b.test_acc).dropna()
    out[name] = f"{d.mean():.1f}".replace("-", "{-}")
    out[name + "CI"] = f"{d.mean():+.1f} \\pm {ci(d):.1f}"
    out[name + "Wins"] = f"{int((d > 0).sum())} of {len(d)}"


for short, arm in {"Full": "teacher_full", "TA": "teacher_a", "TB": "teacher_b",
                   "SFull": "student_full", "WAvg": "weight_average", "BAvg": "body_average",
                   "SAvg": "student_of_average", "Fus": "fusion", "Real": "fusion_real_digits",
                   "Other": "fusion_other_start", "Init": "untrained"}.items():
    put("m" + short, "main", arm)
    put("mHalf" + short, "main", arm, "test_acc_half_given")
put("mCos", "main", "fusion", "cos_avg", 1, 2)
put("mOut", "main", "fusion", "outside_plane")
put("mCosAvg", "main", "student_of_average", "cos_avg", 1, 2)
for short, arm in {"WAvg": "weight_average", "BAvg": "body_average",
                   "SAvg": "student_of_average", "Fus": "fusion"}.items():
    put("c" + short, "confirm", arm)
    put("cHalf" + short, "confirm", arm, "test_acc_half_given")
    if short != "Fus":
        diff("cVs" + short, pick("confirm", "fusion"), pick("confirm", arm))
        diff("mVs" + short, pick("main", "fusion"), pick("main", arm))
        diff("rVs" + short, pick("repair", "fusion", repair="none"), pick("repair", arm, repair="none"))
put("eInit", "ensemble", "ensemble_initial_head")
put("eOwn", "ensemble", "ensemble_own_heads")
fus = pick("confirm", "fusion").test_acc
out["corrEns"] = f"{fus.corr(pick('ensemble', 'ensemble_initial_head').test_acc):.2f}"
out["corrAvg"] = f"{fus.corr(pick('confirm', 'weight_average').test_acc):.2f}"
diff("eVsFus", pick("ensemble", "ensemble_initial_head"), pick("confirm", "fusion"))
full, own, ini, stu, full_ini = (100 * pick(*a).test_acc.mean() for a in (
    ("order", "teacher_full"), ("ensemble", "ensemble_own_heads"),
    ("ensemble", "ensemble_initial_head"), ("confirm", "fusion"),
    ("order", "teacher_full_initial_head")))      # all on seeds 10-39
out |= {"lossSplit": f"{full - own:.1f}", "lossHead": f"{own - ini:.1f}",
        "lossImit": f"{ini - stu:.1f}", "lossAll": f"{full - stu:.1f}",
        "revHead": f"{full - full_ini:.1f}", "revSplit": f"{full_ini - ini:.1f}"}
put("eJoined", "order", "ensemble_joined")
put("oFull", "order", "teacher_full")
conf = sum(np.array(c) for c in pick("confirm", "fusion").confusion)
off = conf.sum() - conf.trace()
out["cross"] = f"{100 * (conf[:5, 5:].sum() + conf[5:, :5].sum()) / off:.0f}"
for how in ("none", "unlabelled", "labelled"):
    put("rep" + how.title(), "repair", "fusion", repair=how)
for s, n in (("apart", "Apart"), ("even_odd", "Even"), ("together", "Tog")):
    put("sp" + n, "split", "fusion", split=s)
    put("spW" + n, "split", "weight_average", split=s)
diff("spTogVs", pick("split", "fusion", split="together"), pick("split", "fusion", split="apart"))
diff("spEvenVs", pick("split", "fusion", split="even_odd"), pick("split", "fusion", split="apart"))
for n, w in ((1, "One"), (3, "Three"), (10, "Ten"), (30, "Thirty"), (100, "Hundred")):
    put("aux" + w, "aux", "fusion", n_aux=n)
for w, n in ((64, "XS"), (128, "S"), (256, "M"), (512, "L"), (1024, "XL")):
    for short, arm in (("F", "fusion"), ("W", "weight_average"), ("B", "body_average"),
                       ("S", "student_of_average")):
        put(f"wd{short}{n}", "width", arm, width=w)
for short, arm in (("F", "fusion"), ("W", "weight_average"), ("B", "body_average"),
                   ("S", "student_of_average")):
    if len(df[df.experiment == "budget"]):
        put(f"bud{short}", "budget", arm)
for k in ("uniform", "gaussian", "blurry", "strokes", "disagree"):
    put("st" + k.title(), "static", "fusion", kind=k)
for share, n in ((.25, "Q"), (.5, "H"), (.75, "T")):
    for short, arm in (("F", "fusion"), ("W", "weight_average")):
        put(f"li{short}{n}", "liar", arm, "test_eights_called_3", share=share)
for t in ("teach", "unteach"):
    for short, arm in (("S", "static"), ("W", "weights"), ("B", "weights_body")):
        for col, c in (("test_acc_5_9", "Hi"), ("test_acc_0_4", "Lo"), ("test_acc_half_given", "Hg")):
            put(f"un{t.title()}{short}{c}", "unteach", arm, col, task=t, alpha=1.0)
put("unHalfHi", "unteach", "weights", "test_acc_5_9", task="unteach", alpha=0.5)
put("unHalfLo", "unteach", "weights", "test_acc_0_4", task="unteach", alpha=0.5)
for s, n in (("both", "Both"), ("body", "Body"), ("heads", "Heads"), ("none", "None")):
    put("maF" + n, "match", "fusion", shared=s)
    put("maS" + n, "match", "student_full", shared=s)
for a, n in (("fusion", "Fus"), ("fusion_real_digits", "Real"), ("fusion_strokes", "Str"),
             ("teach", "Teach"), ("unteach", "Unt")):
    put("fitS" + n, "fit", a, "fit_static", digits=0)
    put("fitD" + n, "fit", a, "fit_digits", digits=0)
for n, freeze, name in ((30, True, "Fz"), (300, False, "Big"), (300, True, "BigFz")):
    f = pick("frozen", "fusion", n_aux=n, freeze_aux=freeze)
    put("fr" + name, "frozen", "fusion", n_aux=n, freeze_aux=freeze)
    diff(f"fr{name}VsFus", f, pick("confirm", "fusion"))
    diff(f"fr{name}VsWAvg", f, pick("confirm", "weight_average"))
    diff(f"fr{name}VsBAvg", f, pick("confirm", "body_average"))
    diff(f"fr{name}VsEns", f, pick("ensemble", "ensemble_initial_head"))
put("fgTargetHi", "forget", "target", "test_acc_5_9")
put("fgTargetLo", "forget", "target", "test_acc_0_4")
for n, freeze, name in ((30, False, "Base"), (30, True, "Fz"), (300, False, "Big"),
                        (300, True, "BigFz")):
    for col, c in (("test_acc_5_9", "Hi"), ("test_acc_0_4", "Lo"), ("fit_digits", "Fit"),
                   ("fit_digit_outputs", "Out")):
        put(f"fg{name}{c}", "forget", "static", col, digits=0 if c in ("Fit", "Out") else 1,
            n_aux=n, freeze_aux=freeze)
for short, arm, where in (
        ("Full", "teacher_full", {}), ("TA", "teacher_a", {}), ("TB", "teacher_b", {}),
        ("SFull", "student_full", {}), ("WAvg", "weight_average", {}),
        ("BAvg", "body_average", {}), ("Ens", "ensemble_initial_head", {}),
        ("Fus", "fusion", {"n_aux": 30}), ("Big", "fusion", {"n_aux": 300}),
        ("Target", "forget_target", {}), ("Fg", "forget", {"n_aux": 30}),
        ("FgBig", "forget", {"n_aux": 300})):
    for col, c in (("test_acc", ""), ("test_acc_0_4", "Lo"), ("test_acc_5_9", "Hi"),
                   ("test_acc_half_given", "Hg")):
        put(f"fa{short}{c}", "fashion", arm, col, **where)
for short, n in (("Fus", 30), ("Big", 300)):
    for other, arm in (("WAvg", "weight_average"), ("BAvg", "body_average"),
                       ("Ens", "ensemble_initial_head")):
        diff(f"fa{short}Vs{other}", pick("fashion", "fusion", n_aux=n), pick("fashion", arm))
for exp, e in (("modest", "mo"), ("modest_fashion", "mf")):
    for kind, n in (("default", "Def"), ("longer", "Long"), ("0.0", "Zero"), ("0.01", "One"),
                    ("0.1", "Ten"), ("1.0", "All")):
        put(e + n, exp, "fusion", teachers=kind)
        put(e + n + "Hg", exp, "fusion", "test_acc_half_given", teachers=kind)
        put(e + n + "Ens", exp, "ensemble_initial_head", teachers=kind)
        if kind != "default":
            diff(f"{e}{n}Vs", pick(exp, "fusion", teachers=kind),
                 pick(exp, "fusion", teachers="default"))
        diff(f"{e}{n}VsW", pick(exp, "fusion", teachers=kind),
             pick(exp, "weight_average", teachers=kind))
target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report" / "numbers.tex"
target.write_text(
    "".join(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}\n" if "of" not in v
            else f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items()))
print(len(out), "numbers written")
