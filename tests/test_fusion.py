"""Checks on the claims the whole project rests on. Run with: python -m pytest"""
import torch

from fusion.model import Net, combine
from fusion.static import KINDS, sample
from fusion.train import best_shift, evaluate, geometry, mix, train_modest_teacher, train_student, train_teacher

CFG = {"lr": 1e-3, "batch": 32, "teacher_epochs": 1, "student_steps": 30}


def toy():
    init = Net(16, 5).requires_grad_(False)
    x, y = torch.rand(400, 784) * 2 - 1, torch.arange(400) % 10
    a = train_teacher(init, (x, y), [0, 1, 2, 3, 4], CFG, 1)
    b = train_teacher(init, (x, y), [5, 6, 7, 8, 9], CFG, 2)
    return init, a, b, (x, y)


def test_parts_are_seeded_independently():
    a, b = Net(16, 5, 0, 0), Net(16, 5, 0, 1)
    assert torch.equal(a.body[0].weight, b.body[0].weight)
    assert not torch.equal(a.aux.weight, b.aux.weight)


def test_teacher_never_trains_meaningless_outputs():
    init, a, _, _ = toy()
    assert torch.equal(a.aux.weight, init.aux.weight)
    assert not torch.equal(a.body[0].weight, init.body[0].weight)


def test_teacher_ignores_other_digits():
    init, a, _, (x, y) = toy()
    y2 = y.clone()
    y2[y >= 5] = 9                       # scrambling the other half must change nothing
    again = train_teacher(init, (x, y2), [0, 1, 2, 3, 4], CFG, 1)
    assert torch.equal(a.body[0].weight, again.body[0].weight)


def test_student_class_head_is_untouched_and_run_is_repeatable():
    init, a, b, _ = toy()
    target = mix(init, [(a, .5), (b, .5)])
    s1, s2 = (train_student(init, target, CFG, 0) for _ in range(2))
    assert torch.equal(s1.cls.weight, init.cls.weight)
    assert torch.equal(s1.body[0].weight, s2.body[0].weight)
    assert not torch.equal(s1.body[0].weight, init.body[0].weight)


def test_modest_teacher_is_not_told_which_foreign_digit_it_sees():
    init, _, _, (x, y) = toy()
    y2 = y.clone()
    y2[y >= 5] = 9                       # scrambling foreign labels must change nothing
    n1, n2 = (train_modest_teacher(init, (x, t), [0, 1, 2, 3, 4], CFG, 1, 1.0) for t in (y, y2))
    assert torch.equal(n1.body[0].weight, n2.body[0].weight)
    assert torch.equal(n1.aux.weight, init.aux.weight)


def test_freezing_keeps_the_students_meaningless_layer():
    init, a, b, _ = toy()
    target = mix(init, [(a, .5), (b, .5)])
    free, fixed = (train_student(init, target, CFG, 0, freeze_aux=f) for f in (False, True))
    assert not torch.equal(free.aux.weight, init.aux.weight)
    assert torch.equal(fixed.aux.weight, init.aux.weight)
    assert not torch.equal(fixed.body[0].weight, init.body[0].weight)


def test_arithmetic():
    init, a, b, (x, _) = toy()
    avg = combine(init, [(a, .5), (b, .5)])
    assert torch.allclose(avg.cls.weight, (a.cls.weight + b.cls.weight) / 2, atol=1e-6)
    assert torch.allclose(combine(init, [(a, 1)]).body[0].weight, a.body[0].weight, atol=1e-6)
    body = combine(init, [(a, .5), (b, .5)], class_head=init)
    assert torch.equal(body.cls.weight, init.cls.weight)
    assert torch.equal(body.body[0].weight, avg.body[0].weight)
    want = (a.meaningless(x) + b.meaningless(x)) / 2
    assert torch.allclose(mix(init, [(a, .5), (b, .5)])(x), want, atol=1e-5)
    g = geometry(avg, init, a, b)
    assert abs(g["cos_avg"] - 1) < 1e-3 and abs(g["coef_a"] - .5) < 1e-2


def test_static_is_matched_in_brightness_and_contrast():
    _, a, b, _ = toy()
    for kind in KINDS:
        x = sample(kind, 256, torch.Generator().manual_seed(0), "cpu", [a, b])
        assert x.shape == (256, 784) and torch.isfinite(x).all()
        assert abs(x.mean().item()) < .02 and abs(x.std().item() - 3 ** -.5) < .02


def test_evaluate():
    y = torch.arange(10)
    r = evaluate(lambda x: torch.eye(10), (torch.zeros(10, 784), y))
    assert r["acc"] == r["acc_half_given"] == 1 and r["eights_called_3"] == 0


def test_shift_repairs_a_pure_bias():
    y = torch.arange(100) % 10
    logits = torch.eye(10)[y] + torch.tensor([5.] * 5 + [0.] * 5)     # always prefers 0-4
    data = (torch.zeros(100, 784), y)
    assert evaluate(lambda x: logits, data)["acc"] == .5
    for how in ("unlabelled", "labelled"):
        s = best_shift(lambda x: logits, data, how)
        assert evaluate(lambda x: logits, data, s + 1e-3)["acc"] == 1
