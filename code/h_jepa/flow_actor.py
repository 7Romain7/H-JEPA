"""Multimodal Conditional Flow-Matching goal-conditioned actor on frozen JEPA latents.

Drop-in replacement for LatentActor (same .in_dim, .action_dim, .action_block, forward(z, g))
so it works seamlessly with both LatentActorSolver (++gcrl_policy=...) and policy-warm-started
CEMSolver (++proposal_policy=...).
"""

import math
import torch
import torch.nn as nn


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = t[..., None] * freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LatentFlowActor(nn.Module):
    """Conditional Flow-Matching actor pi(a | z_t, z_g) via rectified flow ODE."""

    def __init__(
        self,
        in_dim: int = 192,
        action_dim: int = 10,
        hidden: int = 512,
        depth: int = 3,
        action_block: int = 5,
        time_dim: int = 64,
        n_ode_steps: int = 10,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.action_block = int(action_block)
        self.n_ode_steps = int(n_ode_steps)
        self.time_emb = SinusoidalTimeEmb(time_dim)

        layers: list[nn.Module] = []
        d_in = 2 * self.in_dim + self.action_dim + time_dim
        for _ in range(depth):
            layers.append(nn.Linear(d_in, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d_in = hidden
        layers.append(nn.Linear(hidden, self.action_dim))
        self.net = nn.Sequential(*layers)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        return self.net(torch.cat([x_t, te, z, g], dim=-1))

    def forward(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z, g = torch.broadcast_tensors(z, g)
        lead = z.shape[:-1]
        x = torch.randn((*lead, self.action_dim), device=z.device, dtype=z.dtype)
        dt = 1.0 / self.n_ode_steps
        for step in range(self.n_ode_steps):
            t = torch.full(lead, (step + 0.5) * dt, device=z.device, dtype=z.dtype)
            v = self.velocity(x, t, z, g)
            x = x + dt * v
        return x
