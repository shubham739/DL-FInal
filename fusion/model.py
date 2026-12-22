"""The MLP, plus arithmetic on whole networks."""
import copy

import torch
import torch.nn as nn


class Net(nn.Module):
    """A two-hidden-layer body with a 10-way class head and an auxiliary head.

    The auxiliary outputs have no meaning and are never trained by a teacher.
    Each part has its own seed so that parts can be matched independently.
    """

    def __init__(self, width=256, n_aux=30, body_seed=0, head_seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(10_000 + body_seed)
            self.body = nn.Sequential(nn.Linear(784, width), nn.ReLU(),
                                      nn.Linear(width, width), nn.ReLU())
            torch.manual_seed(20_000 + head_seed)
            self.cls = nn.Linear(width, 10)
            self.aux = nn.Linear(width, n_aux)

    def classify(self, x):
        return self.cls(self.body(x))

    def meaningless(self, x):
        return self.aux(self.body(x))


@torch.no_grad()
def combine(init, terms, class_head=None):
    """Weight arithmetic: init + sum of alpha * (network - init).

    `class_head` keeps that network's class head and combines only the bodies.
    This is the fair comparison for students, whose class head never changes.
    """
    out = copy.deepcopy(init)
    for name, p in out.named_parameters():
        base = p.clone()
        for net, alpha in terms:
            p += alpha * (net.get_parameter(name) - base)
    if class_head is not None:
        out.cls.load_state_dict(class_head.cls.state_dict())
    return out


@torch.no_grad()
def body_vector(net):
    return torch.cat([p.flatten() for p in net.body.parameters()])
