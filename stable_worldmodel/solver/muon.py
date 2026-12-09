"""Muon as the optimizer of the gradient-based planner (GradientSolver).

The planner optimizes a tensor of action plans of shape
(n_envs, num_samples, horizon, action_dim). Muon treats every trailing
(horizon, action_dim) matrix as one plan and replaces its momentum by the
nearest semi-orthogonal matrix (all singular values set to ~1, computed by a
Newton-Schulz iteration), independently for each env and each sample.

This only changes the planner's inner optimization over actions; the world
model is trained as usual (AdamW).

Use it from an eval config:

    solver:
      optimizer_cls:
        _target_: hydra.utils.get_class
        path: stable_worldmodel.solver.muon.Muon
      optimizer_kwargs:
        lr: 0.05

Step size. An orthogonalized (m, n) matrix has an element RMS of
1 / sqrt(max(m, n)). Each update is rescaled by update_rms * sqrt(max(m, n)),
so with update_rms=1 one Muon step moves the plan as much, in RMS, as an early
AdamW step (whose update is close to sign(grad)) with the same lr.
"""

import torch

# Quintic Newton-Schulz coefficients of the reference Muon implementation
# (K. Jordan, 2024): fast convergence of singular values towards [0.7, 1.2].
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Approximately orthogonalize every trailing matrix of G (batched)."""
    assert G.ndim >= 2, 'Muon needs matrices: at least 2 dimensions'
    a, b, c = _NS_COEFFS
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:  # iterate on the wide side: smaller Gram matrix
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalization on each trailing matrix.

    Args:
        params: tensors with at least 2 dimensions; the last two form a matrix.
        lr: step size (see the module docstring for its scale).
        momentum: momentum coefficient.
        nesterov: Nesterov momentum, as in the reference implementation.
        ns_steps: Newton-Schulz iterations.
        update_rms: target element RMS of an update, before lr.
        weight_decay: decoupled weight decay (off by default for planning).
    """

    def __init__(
        self,
        params,
        lr: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        update_rms: float = 1.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0:
            raise ValueError(f'Invalid lr: {lr}')
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f'Invalid momentum: {momentum}')
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            update_rms=update_rms,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim < 2:
                    raise ValueError(
                        f'Muon needs parameters with >= 2 dims, got {tuple(p.shape)}'
                    )
                grad = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - group['momentum'])
                update = (
                    grad.lerp(buf, group['momentum'])
                    if group['nesterov']
                    else buf
                )

                ortho = zeropower_via_newtonschulz5(update, group['ns_steps'])
                scale = group['update_rms'] * max(p.size(-2), p.size(-1)) ** 0.5

                if group['weight_decay'] != 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(ortho, alpha=-group['lr'] * scale)

        return loss
