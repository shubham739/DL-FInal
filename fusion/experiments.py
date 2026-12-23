"""Every experiment in the report. Each function yields (arm, settings, network, extras)."""
import torch

from .data import load_fashion
from .model import Net, combine
from .static import sample
from .train import (best_shift, confusion, evaluate, geometry, mix, train_modest_teacher,
                    train_student, train_teacher)

LOW, HIGH, ALL = list(range(5)), list(range(5, 10)), list(range(10))


class Bench:
    """Shared pieces for one seed: the initial network, the data and the teachers."""

    def __init__(self, data, cfg, seed, device, width=None, n_aux=None):
        self.data, self.cfg, self.seed, self.device = data, cfg, seed, device
        self.width, self.n_aux = width or cfg["width"], n_aux or cfg["n_aux"]
        self.init = self.net(seed, seed)
        self._cache = {}

    def net(self, body_seed, head_seed):
        net = Net(self.width, self.n_aux, body_seed, head_seed)
        return net.to(self.device).requires_grad_(False)

    def teacher(self, name):
        classes, relabel = {"A": (LOW, None), "B": (HIGH, None), "full": (ALL, None),
                            "liar": (ALL, (8, 3))}[name]
        if name not in self._cache:
            offset = {"A": 1, "B": 2, "full": 3, "liar": 4}[name]
            self._cache[name] = train_teacher(self.init, self.data["train"], classes, self.cfg,
                                              10 * self.seed + offset, relabel)
        return self._cache[name]

    def student(self, target, init=None, **kw):
        return train_student(init or self.init, target, self.cfg, self.seed, **kw)

    def fusion(self, **kw):
        a, b = self.teacher("A"), self.teacher("B")
        return self.student(mix(self.init, [(a, .5), (b, .5)]), **kw)


def main(bench):
    """Baseline, fusion and the breakdown of the gap to weight averaging."""
    a, b, full, init = bench.teacher("A"), bench.teacher("B"), bench.teacher("full"), bench.init
    avg = combine(init, [(a, .5), (b, .5)])
    path = []

    def track(step, net):
        path.append({"step": step, **geometry(net, init, a, b),
                     "val_acc": evaluate(net.classify, bench.data["val"])["acc"]})

    yield "untrained", {}, init, {}
    yield "teacher_full", {}, full, {}
    yield "teacher_a", {}, a, {}
    yield "teacher_b", {}, b, {}
    yield "weight_average", {}, avg, {}
    yield "body_average", {}, combine(init, [(a, .5), (b, .5)], class_head=init), {}
    yield "student_full", {}, bench.student(full.meaningless), {}
    yield "student_of_average", {}, bench.student(avg.meaningless), {}
    fused = bench.fusion(track=track)
    yield "fusion", {}, fused, {"path": path}
    yield "fusion_real_digits", {}, bench.fusion(images=bench.data["train"][0]), {}
    other = bench.net(bench.seed + 500, bench.seed + 500)
    yield "fusion_other_start", {}, bench.fusion(init=other), {}


def _fusion_trio(bench, settings):
    a, b = bench.teacher("A"), bench.teacher("B")
    avg = combine(bench.init, [(a, .5), (b, .5)])
    yield "weight_average", settings, avg, {}
    yield ("body_average", settings,
           combine(bench.init, [(a, .5), (b, .5)], class_head=bench.init), {})
    yield "student_of_average", settings, bench.student(avg.meaningless), {}
    yield "fusion", settings, bench.fusion(), {}


def aux(bench):
    """Sweep 1: number of meaningless outputs."""
    for n in bench.cfg["aux_sweep"]:
        sized = Bench(bench.data, bench.cfg, bench.seed, bench.device, n_aux=n)
        yield from _fusion_trio(sized, {"n_aux": n})


def width(bench):
    """Sweep 2: network width."""
    for w in bench.cfg["width_sweep"]:
        sized = Bench(bench.data, bench.cfg, bench.seed, bench.device, width=w)
        yield from _fusion_trio(sized, {"width": w})


def liar(bench):
    """Failure case: one of two teachers was taught that 8s are 3s."""
    honest, lying = bench.teacher("full"), bench.teacher("liar")
    for share in bench.cfg["liar_shares"]:
        terms = [(honest, 1 - share), (lying, share)]
        yield "weight_average", {"share": share}, combine(bench.init, terms), {}
        yield ("body_average", {"share": share},
               combine(bench.init, terms, class_head=bench.init), {})
        yield "fusion", {"share": share}, bench.student(mix(bench.init, terms)), {}


def static(bench):
    """Extra 1: does the kind of static matter?"""
    pair = [bench.teacher("A"), bench.teacher("B")]
    for kind in bench.cfg["static_kinds"]:
        yield "fusion", {"kind": kind}, bench.fusion(kind=kind, teachers=pair), {}


def unteach(bench):
    """Extra 2: add digits 5-9 to teacher A, or remove them from the full teacher."""
    a, b, full, init = bench.teacher("A"), bench.teacher("B"), bench.teacher("full"), bench.init
    for alpha in bench.cfg["alphas"]:
        for task, start, sign in (("teach", a, 1), ("unteach", full, -1)):
            terms = [(start, 1), (b, sign * alpha)]
            s = {"task": task, "alpha": alpha}
            yield "weights", s, combine(init, terms), {}
            yield "weights_body", s, combine(init, terms, class_head=start), {}
            yield "static", s, bench.student(mix(init, terms), init=start), {}


def match(bench):
    """Which part of the starting point has to be shared with the teachers?"""
    s, o = bench.seed, bench.seed + 500
    full = bench.teacher("full")
    for shared, seeds in {"both": (s, s), "body": (s, o), "heads": (o, s), "none": (o, o)}.items():
        start = bench.net(*seeds)
        yield "student_full", {"shared": shared}, bench.student(full.meaningless, init=start), {}
        yield "fusion", {"shared": shared}, bench.fusion(init=start), {}


def repair(bench):
    """Follow-up 1: is the gap only a bad choice between the two halves?

    One number, added to the logits of 5-9, is fitted on validation images: either with
    labels, or without labels by asking for as many predictions below 5 as above.
    """
    a, b, full, init = bench.teacher("A"), bench.teacher("B"), bench.teacher("full"), bench.init
    terms = [(a, .5), (b, .5)]
    avg = combine(init, terms)
    nets = {"weight_average": avg, "body_average": combine(init, terms, class_head=init),
            "student_of_average": bench.student(avg.meaningless), "fusion": bench.fusion(),
            "student_full": bench.student(full.meaningless)}
    for arm, net in nets.items():
        for how in ("none", "unlabelled", "labelled"):
            shift = best_shift(net.classify, bench.data["val"], how)
            yield arm, {"repair": how}, net, {"shift": shift}


def budget(bench):
    """Follow-up 2: are the widest students simply under-trained?"""
    wide = Bench(bench.data, bench.cfg | {"student_steps": bench.cfg["long_steps"]},
                 bench.seed, bench.device, width=1024)
    for arm, settings, net, extra in _fusion_trio(wide, {"width": 1024}):
        yield arm, settings | {"steps": bench.cfg["long_steps"]}, net, extra


@torch.no_grad()
def _fit(net, target, start, x):
    """Share of the requested change in meaningless outputs that the network made."""
    goal, before = target(x), start.meaningless(x)
    return 1 - ((net.meaningless(x) - goal).pow(2).sum() / (before - goal).pow(2).sum()).item()


def fit(bench):
    """Follow-up 3: did each student do what it was asked, on static and on digits?"""
    a, b, full, init = bench.teacher("A"), bench.teacher("B"), bench.teacher("full"), bench.init
    fuse = mix(init, [(a, .5), (b, .5)])
    images = bench.data["train"][0]
    jobs = {"fusion": (fuse, init, {}), "fusion_real_digits": (fuse, init, {"images": images}),
            "fusion_strokes": (fuse, init, {"kind": "strokes"}),
            "teach": (mix(init, [(a, 1), (b, 1)]), a, {}),
            "unteach": (mix(init, [(full, 1), (b, -1)]), full, {})}
    gen = torch.Generator(device=bench.device).manual_seed(12345)
    noise = sample("uniform", 5000, gen, bench.device)
    for arm, (target, start, kw) in jobs.items():
        net = bench.student(target, init=start, **kw)
        yield arm, {}, net, {"fit_static": _fit(net, target, start, noise),
                             "fit_digits": _fit(net, target, start, bench.data["val"][0])}


def confirm(bench):
    """Follow-up 4: the main comparison again, on seeds that were never looked at before."""
    a, b, init = bench.teacher("A"), bench.teacher("B"), bench.init
    terms = [(a, .5), (b, .5)]
    avg = combine(init, terms)
    for arm, net in (("weight_average", avg),
                     ("body_average", combine(init, terms, class_head=init)),
                     ("student_of_average", bench.student(avg.meaningless)),
                     ("fusion", bench.fusion())):
        yield arm, {}, net, {"confusion": confusion(net.classify, bench.data["test"])}


SPLITS = {"apart": LOW, "even_odd": [0, 2, 4, 6, 8], "together": [3, 4, 5, 8, 9]}


def split(bench):
    """Follow-up 5: does fusion improve when one teacher sees all the look-alike digits?

    The default split separates 4|9, 3|5, 3|8 and 2|7. `together` gives 3, 4, 5, 8 and 9
    to one teacher; `even_odd` lies in between.
    """
    for name, first in SPLITS.items():
        rest = [d for d in ALL if d not in first]
        a, b = (train_teacher(bench.init, bench.data["train"], c, bench.cfg, 10 * bench.seed + i)
                for i, c in ((1, first), (2, rest)))
        terms = [(a, .5), (b, .5)]
        fused = bench.student(mix(bench.init, terms))
        for arm, net in (("weight_average", combine(bench.init, terms)), ("fusion", fused)):
            yield arm, {"split": name}, net, {"first_half": first}


class Ensemble:
    """Average of the teachers' logits, read out by their own or the initial class head."""

    def __init__(self, nets, class_head=None):
        self.nets, self.head = nets, class_head

    def classify(self, x):
        return sum((self.head or n).cls(n.body(x)) for n in self.nets) / len(self.nets)


def ensemble(bench):
    """Follow-up 6: what the student should reach if it imitated its target perfectly.

    Teachers never train the meaningless head V, so the target is V (h_A + h_B) / 2: the
    average of the teachers' features. Read by the student's class head, that average is
    an ensemble of the teachers with the initial class head. Same seeds as `confirm`.
    """
    pair = [bench.teacher("A"), bench.teacher("B")]
    yield "ensemble_initial_head", {}, Ensemble(pair, bench.init), {}
    yield "ensemble_own_heads", {}, Ensemble(pair), {}


class Target:
    """A combination of the teachers' features, read by one class head.

    It is what a student would become if it matched its target in every feature.
    """

    def __init__(self, terms, class_head):
        self.terms, self.head = terms, class_head

    def classify(self, x):
        return self.head.cls(sum(w * net.body(x) for net, w in self.terms))


def frozen(bench):
    """Follow-up 7: does fusion depend on the student also training its meaningless layer V?

    Same seeds as `confirm`, which holds the matching runs with V trained and 30 outputs.
    """
    for n, freeze in ((30, True), (300, False), (300, True)):
        sized = Bench(bench.data, bench.cfg, bench.seed, bench.device, n_aux=n)
        yield "fusion", {"n_aux": n, "freeze_aux": freeze}, sized.fusion(freeze_aux=freeze), {}


@torch.no_grad()
def _digit_fit(net, goal, start, x):
    """Like `_fit`, but for the digit outputs, which the student never sees."""
    want = goal.classify(x)
    return 1 - ((net.classify(x) - want).pow(2).sum()
                / (start.classify(x) - want).pow(2).sum()).item()


def forget(bench):
    """Follow-up 8: why does removing digits 5-9 through static fail?

    Two suspects: the student can move V instead of its features, and 30 outputs
    constrain only 30 of the 256 feature directions. `target` is perfect imitation.
    """
    images = bench.data["val"][0]
    for n in (30, 300):
        sized = Bench(bench.data, bench.cfg, bench.seed, bench.device, n_aux=n)
        b, full, init = sized.teacher("B"), sized.teacher("full"), sized.init
        goal = Target([(full, 1), (b, -1), (init, 1)], full)
        if n == 30:                      # the target's digit outputs do not depend on n
            yield "target", {}, goal, {}
        target = mix(init, [(full, 1), (b, -1)])
        for freeze in (False, True):
            net = sized.student(target, init=full, freeze_aux=freeze)
            yield "static", {"n_aux": n, "freeze_aux": freeze}, net, {
                "fit_digits": _fit(net, target, full, images),
                "fit_digit_outputs": _digit_fit(net, goal, full, images)}


class Joined:
    """Teacher A's outputs for 0-4 next to teacher B's outputs for 5-9."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def classify(self, x):
        return torch.cat([self.a.classify(x)[:, :5], self.b.classify(x)[:, 5:]], 1)


def order(bench):
    """Follow-up 9: the steps of the loss breakdown in the other order. Seeds of `confirm`."""
    full = bench.teacher("full")
    yield "teacher_full", {}, full, {}
    yield "teacher_full_initial_head", {}, Target([(full, 1)], bench.init), {}
    yield "ensemble_joined", {}, Joined(bench.teacher("A"), bench.teacher("B")), {}


def fashion(bench):
    """Follow-up 10: do the main results hold on clothes instead of digits?

    Every setting is the one chosen for MNIST. Teacher A learns classes 0-4, B 5-9.
    """
    data = {"data": load_fashion(device=str(bench.device))}
    for n in (30, 300):
        b = Bench(data["data"], bench.cfg, bench.seed, bench.device, n_aux=n)
        one, two, full, init = b.teacher("A"), b.teacher("B"), b.teacher("full"), b.init
        if n == 30:
            terms = [(one, .5), (two, .5)]
            yield "teacher_full", {}, full, data
            yield "teacher_a", {}, one, data
            yield "teacher_b", {}, two, data
            yield "student_full", {}, b.student(full.meaningless), data
            yield "weight_average", {}, combine(init, terms), data
            yield "body_average", {}, combine(init, terms, class_head=init), data
            yield "ensemble_initial_head", {}, Ensemble([one, two], init), data
            yield "forget_target", {}, Target([(full, 1), (two, -1), (init, 1)], full), data
        yield "fusion", {"n_aux": n}, b.fusion(), data
        forget_net = b.student(mix(init, [(full, 1), (two, -1)]), init=full, freeze_aux=n == 300)
        yield "forget", {"n_aux": n, "freeze_aux": n == 300}, forget_net, data


def modest(bench, data=None):
    """Follow-up 11: can the student choose between halves if its teachers know their limits?

    Teachers see a share of the other half, labelled only "not mine". `longer` is the
    control: ordinary teachers trained for as many steps as those with share 1. Share 0
    is a second control: the changed loss without any foreign image.
    """
    data = data or bench.data
    init, extra = bench.init, {"data": data}
    for name in bench.cfg.get("teacher_kinds", ("default", "longer", 0.0, 0.01, 0.1, 1.0)):
        pair = []
        for i, classes in ((1, LOW), (2, HIGH)):
            seed = 10 * bench.seed + i
            if isinstance(name, float):
                net = train_modest_teacher(init, data["train"], classes, bench.cfg, seed, name)
            else:
                scale = 2 if name == "longer" else 1
                cfg = bench.cfg | {"teacher_epochs": scale * bench.cfg["teacher_epochs"]}
                net = train_teacher(init, data["train"], classes, cfg, seed)
            pair.append(net)
        s, terms = {"teachers": str(name)}, [(pair[0], .5), (pair[1], .5)]
        yield "weight_average", s, combine(init, terms), extra
        yield "ensemble_initial_head", s, Ensemble(pair, init), extra
        yield "fusion", s, bench.student(mix(init, terms)), extra


def modest_fashion(bench):
    """The same on Fashion-MNIST."""
    yield from modest(bench, load_fashion(device=str(bench.device)))


EXPERIMENTS = {f.__name__: f for f in (main, aux, width, liar, static, unteach, match,
                                       repair, budget, fit, confirm, split, ensemble,
                                       frozen, forget, order, fashion, modest,
                                       modest_fashion)}
