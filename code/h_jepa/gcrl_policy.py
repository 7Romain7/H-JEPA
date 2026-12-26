"""Model-free goal-conditioned policies on frozen level-1 H-JEPA latents.

Provides a lightweight reference baseline (GCBC, GCIVL-AWR, HILP-AWR) trained on the same
frozen encoder latents as the cost heads and evaluated on the exact same dev/conf tasks via
planning_eval.py (++gcrl_policy=<path-to-policy.pt>).
"""

import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from cost_heads import mlp


class LatentActor(nn.Module):
    """Deterministic goal-conditioned actor pi(z_t, z_g) -> normalized action chunk."""

    def __init__(
        self,
        in_dim: int = 192,
        action_dim: int = 10,
        hidden: int = 512,
        depth: int = 3,
        action_block: int = 5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.action_block = int(action_block)
        self.net = mlp(2 * self.in_dim, hidden, self.action_dim, depth=depth)

    def forward(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z, g = torch.broadcast_tensors(z, g)
        return self.net(torch.cat([z, g], dim=-1))


class LatentActorSolver(nn.Module):
    """Drop-in Solver wrapper around a trained LatentActor for WorldModelPolicy.

    Encodes the current observation and goal with the frozen world-model encoder (including
    proprio when present, e.g. Visual AntMaze) and queries LatentActor in a single forward
    pass, returning a 1-step chunk of shape (B, 1, action_dim * action_block).
    """

    def __init__(
        self,
        model: nn.Module,
        actor: LatentActor,
        device: str | torch.device = 'cuda',
        seed: int = 1234,
    ) -> None:
        super().__init__()
        self.model = model
        self.actor = actor.to(device).eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(seed)
        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None
        self.solve_records: list[dict] = []

    def configure(
        self,
        *,
        action_space: gym.Space,
        n_envs: int,
        config: Any,
        level: int = 1,
    ) -> None:
        self._action_space = action_space
        self._n_envs = int(n_envs)
        self._config = config
        self.level = int(level)
        self._action_dim = int(np.prod(action_space.shape[1:]))
        expected = self._action_dim * int(config.action_block)
        if self.actor.action_dim != expected:
            raise ValueError(
                f'LatentActor output dim ({self.actor.action_dim}) != '
                f'action_dim * action_block ({expected})'
            )

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        if self._action_dim is None or self._config is None:
            return self.actor.action_dim
        return self._action_dim * int(self._config.action_block)

    @property
    def horizon(self) -> int:
        return 1

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    @torch.inference_mode()
    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
        planning_horizon: int | None = None,
        steps_taken: int | None = None,
        eval_budget: int | None = None,
    ) -> dict:
        t0 = time.time()
        dev = self.device
        obs = {k: v.to(dev) for k, v in info_dict.items() if torch.is_tensor(v)}

        # Encode current observation (matches JEPA.rollout)
        enc_obs = {k: v for k, v in obs.items() if not k.startswith('goal') and k != 'action'}
        z = self.model.encode(enc_obs)['embed_0'][:, -1]  # (B, D)

        # Encode goal observation (matches JEPA.get_cost, including goal_proprio on AntMaze)
        enc_goal = {k: v for k, v in obs.items()}
        enc_goal['pixels'] = enc_goal['goal']
        for k in list(enc_goal.keys()):
            if k.startswith('goal_'):
                enc_goal[k[len('goal_') :]] = enc_goal.pop(k)
        enc_goal.pop('action', None)
        g = self.model.encode(enc_goal)['embed_0'][:, -1]  # (B, D)

        act = self.actor(z.float(), g.float()).unsqueeze(1).cpu()  # (B, 1, A * action_block)
        wall = time.time() - t0
        n_envs = z.shape[0]
        self.solve_records.append({
            'level': int(getattr(self, 'level', 1)),
            'horizon': 1,
            'num_samples': 1,
            'n_iters': [1] * n_envs,
            'wall_clock': wall,
            'wall_clock_per_env': [wall / max(1, n_envs)] * n_envs,
        })
        return {'actions': act, 'predictions': {}}
