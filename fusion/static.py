"""Input generators for distillation. None of them contains a real digit.

Every kind except `uniform` is rescaled per image to the mean (0) and standard
deviation (1/sqrt(3)) of uniform noise, so the kinds differ in structure and not
in brightness or contrast.
"""
import torch
import torch.nn.functional as F

STD = 3 ** -0.5
KINDS = ("uniform", "gaussian", "blurry", "strokes", "disagree")


def _match(x):
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6) * STD


def _strokes(n, gen, device):
    """One to three random quadratic curves per image, drawn with soft edges."""
    pts = torch.rand(n, 3, 3, 1, 2, device=device, generator=gen) * 24 + 2
    t = torch.linspace(0, 1, 14, device=device).view(1, 1, -1, 1)
    curve = ((1 - t) ** 2 * pts[:, :, 0] + 2 * t * (1 - t) * pts[:, :, 1]
             + t ** 2 * pts[:, :, 2])                                  # n, 3, 14, 2
    axis = torch.arange(28, device=device, dtype=torch.float32)
    gx = torch.exp(-(curve[..., :1] - axis) ** 2 / 2.0)                # n, 3, 14, 28
    gy = torch.exp(-(curve[..., 1:] - axis) ** 2 / 2.0)
    ink = torch.einsum("nsti,nstj->nsij", gy, gx).clamp(max=1)
    count = torch.randint(1, 4, (n, 1), device=device, generator=gen)
    keep = (torch.arange(3, device=device) < count).view(n, 3, 1, 1)
    return (ink * keep).amax(1).flatten(1)


def sample(kind, n, gen, device, teachers=None):
    """Draw n inputs. `disagree` needs the list of teachers."""
    if kind == "uniform":
        return torch.rand(n, 784, device=device, generator=gen) * 2 - 1
    if kind == "gaussian":
        return _match(torch.randn(n, 784, device=device, generator=gen))
    if kind == "blurry":
        x = torch.randn(n, 1, 32, 32, device=device, generator=gen)
        return _match(F.avg_pool2d(x, 5, stride=1).flatten(1))
    if kind == "strokes":
        return _match(_strokes(n, gen, device))
    if kind == "disagree":  # uniform static, keeping the quarter teachers dispute most
        x = sample("uniform", 4 * n, gen, device)
        gap = (teachers[0].meaningless(x) - teachers[1].meaningless(x)).pow(2).sum(1)
        return x[gap.topk(n).indices]
    raise ValueError(f"unknown static: {kind}")
