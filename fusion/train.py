"""Training of teachers (on digits) and students (on meaningless outputs)."""
import copy

import torch
import torch.nn.functional as F

from .model import body_vector
from .static import sample


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def train_teacher(init, data, classes, cfg, seed, relabel=None):
    """Train a copy of `init` on the digits in `classes` only.

    The loss is restricted to those classes, so a teacher gets no signal that
    the other digits exist. `relabel=(8, 3)` teaches the lie that 8s are 3s.
    """
    x, y = data
    keep = torch.isin(y, torch.tensor(classes, device=y.device))
    x, y = x[keep], y[keep].clone()
    if relabel:
        y[y == relabel[0]] = relabel[1]
    mask = torch.full((10,), -1e9, device=y.device)
    mask[classes] = 0
    net = copy.deepcopy(init).requires_grad_(True)
    params = [*net.body.parameters(), *net.cls.parameters()]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    gen = _generator(y.device, seed)
    for _ in range(cfg["teacher_epochs"]):
        order = torch.randperm(len(x), device=y.device, generator=gen)
        for idx in order.split(cfg["batch"]):
            opt.zero_grad()
            F.cross_entropy(net.classify(x[idx]) + mask, y[idx]).backward()
            opt.step()
    return net.requires_grad_(False)


def train_modest_teacher(init, data, classes, cfg, seed, share):
    """Like `train_teacher`, but also shows a share of the other digits as "not mine".

    A constant logit of 0 stands for "not mine". The teacher learns to push its own
    classes below it on foreign digits. It is never told which foreign digit it sees.
    """
    x, y = data
    gen = _generator(y.device, seed)
    own = torch.isin(y, torch.tensor(classes, device=y.device))
    foreign = (~own).nonzero().flatten()
    pick = torch.randperm(len(foreign), device=y.device, generator=gen)
    keep = torch.cat([own.nonzero().flatten(), foreign[pick[:round(share * len(foreign))]]])
    slot = torch.full((10,), len(classes), device=y.device)         # last slot: "not mine"
    slot[classes] = torch.arange(len(classes), device=y.device)
    x, y = x[keep], slot[y[keep]]
    net = copy.deepcopy(init).requires_grad_(True)
    opt = torch.optim.Adam([*net.body.parameters(), *net.cls.parameters()], lr=cfg["lr"])
    for _ in range(cfg["teacher_epochs"]):
        for idx in torch.randperm(len(x), device=y.device, generator=gen).split(cfg["batch"]):
            opt.zero_grad()
            F.cross_entropy(F.pad(net.classify(x[idx])[:, classes], (0, 1)), y[idx]).backward()
            opt.step()
    return net.requires_grad_(False)


def train_student(init, target, cfg, seed, kind="uniform", teachers=None,
                  images=None, track=None, freeze_aux=False):
    """Train a copy of `init` to match target(x) with its auxiliary outputs.

    Only the auxiliary outputs enter the loss, so the class head never changes.
    The student's own auxiliary head V is trained too, so it can fit the target partly
    by moving V. `freeze_aux=True` keeps V at its initial value (see experiments.frozen).
    `images` replaces the static with real digits, still without labels.
    `track(step, net)` is called at log-spaced steps.
    """
    net = copy.deepcopy(init).requires_grad_(True)
    device = next(net.parameters()).device
    params = [*net.body.parameters()] + ([] if freeze_aux else [*net.aux.parameters()])
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    steps = cfg["student_steps"]
    # Decay to zero so that the comparison is not dominated by optimiser noise.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = _generator(device, 777_000 + seed)
    marks = {round(steps * (i / 12) ** 2) for i in range(13)}
    for step in range(steps + 1):
        if track and step in marks:
            track(step, net)
        if step == steps:
            break
        with torch.no_grad():
            if images is not None:
                idx = torch.randint(len(images), (cfg["batch"],), device=device, generator=gen)
                x = images[idx]
            else:
                x = sample(kind, cfg["batch"], gen, device, teachers)
            goal = target(x)
        opt.zero_grad()
        loss = F.mse_loss(net.meaningless(x), goal)
        loss.backward()
        opt.step()
        sched.step()
    net.final_loss = loss.item()
    return net.requires_grad_(False)


def mix(init, terms):
    """Output arithmetic: init(x) + sum of alpha * (network(x) - init(x))."""
    def target(x):
        base = init.meaningless(x)
        return base + sum(a * (net.meaningless(x) - base) for net, a in terms)
    return target


@torch.no_grad()
def best_shift(classify, data, how):
    """One number to add to the logits of 5-9, fitted on `data` (see experiments.repair)."""
    if how == "none":
        return 0.0
    x, y = data
    logits = classify(x)
    gap = logits[:, :5].amax(1) - logits[:, 5:].amax(1)   # predict 5-9 when shift > gap
    if how == "unlabelled":
        return gap.median().item()
    shifts = torch.quantile(gap, torch.linspace(0, 1, 401, device=gap.device))
    right_low = (logits[:, :5].argmax(1) == y)
    right_high = (logits[:, 5:].argmax(1) + 5 == y)
    acc = [torch.where(s > gap, right_high, right_low).float().mean().item() for s in shifts]
    return shifts[max(range(len(acc)), key=acc.__getitem__)].item()


@torch.no_grad()
def evaluate(classify, data, shift=0.0, first_half=(0, 1, 2, 3, 4)):
    """Accuracy overall, per half, and with the correct half given for free."""
    x, y = data
    logits = classify(x)
    logits = torch.cat([logits[:, :5], logits[:, 5:] + shift], 1)
    pred, low = logits.argmax(1), y < 5
    first = torch.zeros(10, dtype=torch.bool, device=y.device)
    first[list(first_half)] = True
    same_teacher = first[y][:, None] == first[None]        # digits taught together with y
    right = (pred == y).float()
    within = logits.masked_fill(~same_teacher, -torch.inf).argmax(1)
    return {
        "acc": right.mean().item(),
        "acc_0_4": right[low].mean().item(),
        "acc_5_9": right[~low].mean().item(),
        "acc_half_given": (within == y).float().mean().item(),
        "eights_called_3": (pred[y == 8] == 3).float().mean().item(),
        "eights_called_8": (pred[y == 8] == 8).float().mean().item(),
    }


@torch.no_grad()
def confusion(classify, data):
    """Counts: rows are true digits, columns are predictions."""
    x, y = data
    return torch.bincount(10 * y + classify(x).argmax(1), minlength=100).view(10, 10).tolist()


@torch.no_grad()
def geometry(net, init, a, b):
    """Where a network sits relative to teachers A and B, in body-weight space."""
    base = body_vector(init)
    d, da, db = (body_vector(n) - base for n in (net, a, b))
    avg = (da + db) / 2
    coef = torch.linalg.lstsq(torch.stack([da, db], 1), d[:, None]).solution.flatten()
    inside = coef[0] * da + coef[1] * db
    return {
        "cos_avg": F.cosine_similarity(d, avg, 0).item(),
        "rel_norm": (d.norm() / avg.norm()).item(),
        "coef_a": coef[0].item(),
        "coef_b": coef[1].item(),
        "outside_plane": ((d - inside).norm() / d.norm().clamp_min(1e-9)).item(),
    }
