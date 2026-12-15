"""Branch-JEPA prediction core. Inputs are encoded contexts and targets.

Run python branch_jepa.py on a CPU with PyTorch. No downloads are made.
"""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))


class BranchJEPA(nn.Module):
    """A bank of predictors, a context router and one shared trajectory decoder."""

    def __init__(self, width=512, k=6, steps=60):
        super().__init__()
        if min(width, k, steps) < 1:
            raise ValueError("width, k and steps must be positive")
        self.steps = steps
        self.predictors = nn.ModuleList(mlp(width, width, width) for _ in range(k))
        self.router = mlp(width, max(1, width // 2), k)
        self.decoder = mlp(width, width, 2 * steps)

    def forward(self, context):
        # Input [batch, width]. The router sees only this context.
        states = torch.stack([head(context) for head in self.predictors], dim=1)
        logits = self.router(context)
        trajectories = self.decoder(F.normalize(states, dim=-1))
        return states, logits, trajectories.unflatten(-1, (self.steps, 2))


def energy_score(atoms, weights, target):
    """Return the discrete Energy Score for each example. Shape [batch]."""
    observed = (atoms - target[:, None]).norm(dim=-1)
    distances = (atoms[:, :, None] - atoms[:, None, :]).norm(dim=-1)
    pair_weights = weights[:, :, None] * weights[:, None, :]
    return (weights * observed).sum(-1) - 0.5 * (pair_weights * distances).sum((1, 2))


def prediction_loss(outputs, latent_target, true_path, objective="full_set"):
    """Prediction terms only. The training pipeline also reconstructs the target."""
    states, logits, paths = outputs
    z = F.normalize(states, dim=-1)
    target = F.normalize(latent_target.detach(), dim=-1)
    scale = sqrt(paths.size(-2))
    x = paths.flatten(2) / scale
    y = true_path.flatten(1) / scale

    if objective == "full_set":
        p = logits.softmax(dim=-1)
        return (energy_score(z, p, target) + energy_score(x, p, y)).mean()
    if objective == "wta":
        # One assignment for the entire trajectory, shared by both prediction losses.
        path_error = (x - y[:, None]).norm(dim=-1)
        latent_error = (z - target[:, None]).norm(dim=-1)
        chosen = path_error.detach().argmin(dim=1)
        fit = (path_error + latent_error).gather(1, chosen[:, None]).mean()
        return fit + F.cross_entropy(logits, chosen)
    raise ValueError("objective must be 'full_set' or 'wta'")


def demo():
    torch.manual_seed(4949)
    model = BranchJEPA(width=32)
    context = torch.randn(3, 32)
    latent_target = torch.randn_like(context)
    true_path = torch.randn(3, 60, 2)
    for objective in ("wta", "full_set"):
        model.zero_grad(set_to_none=True)
        outputs = model(context)
        states, logits, paths = outputs
        states.retain_grad()
        loss = prediction_loss(outputs, latent_target, true_path, objective)
        loss.backward()
        assert torch.isfinite(loss)
        assert paths.shape == (3, 6, 60, 2)
        torch.testing.assert_close(logits.softmax(-1).sum(1), torch.ones(3))
        active = (states.grad.norm(dim=-1) > 0).sum(dim=1).tolist()
        print(f"{objective}: {paths.shape[1]} paths, direct state gradients per scene {active}")


if __name__ == "__main__":
    demo()
