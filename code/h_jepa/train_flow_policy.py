"""Train a Multimodal Flow-Matching GCRL policy (Flow-BC or AWR-Flow) on frozen JEPA latents."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cost_heads_data import FRAMESKIP, Latents, action_stats
from flow_actor import LatentFlowActor

S = FRAMESKIP


def _sample_geom(n: int, gamma: float, gen, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device).clamp_min(1e-7)
    return torch.floor(torch.log(u) / math.log(gamma)).long() + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--latents', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--value-head', default=None)
    p.add_argument('--beta', type=float, default=0.0)
    p.add_argument('--max-weight', type=float, default=100.0)
    p.add_argument('--gamma', type=float, default=0.95)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.05)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--ode-steps', type=int, default=10)
    p.add_argument('--log-every', type=int, default=3000)
    p.add_argument('--train-seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    dev = a.device
    if str(dev).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.train_seed)
    gen = torch.Generator(device=dev).manual_seed(a.train_seed)

    lat = Latents(a.latents, a.seed).to(dev)
    amean, astd = action_stats(a.ckpt)
    raw = np.load(Path(a.latents) / 'meta.npz')['action']
    acts = torch.as_tensor(np.nan_to_num((raw - amean) / astd), dtype=torch.float32, device=dev)

    value_head = None
    if a.value_head and a.beta > 0:
        value_head = torch.load(a.value_head, map_location=dev, weights_only=False).eval()
        for param in value_head.parameters():
            param.requires_grad_(False)

    in_dim = lat.z.shape[-1]
    action_dim = acts.shape[-1] * S

    actor = LatentFlowActor(
        in_dim=in_dim,
        action_dim=action_dim,
        hidden=a.hidden,
        depth=a.depth,
        action_block=S,
        n_ode_steps=a.ode_steps,
        dropout=a.dropout,
    ).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)

    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = lat.sample_starts(a.batch, 1, gen, dev)
        k = _sample_geom(a.batch, a.gamma, gen, dev)
        k_max = (lat.frame_end_t[idx] - 1 - idx) // S
        g_idx = idx + S * torch.minimum(k, k_max)

        zs, zg = lat.z[idx].float(), lat.z[g_idx].float()
        a_idx = idx[:, None] + torch.arange(S, device=dev)[None]
        a_1 = acts[a_idx].reshape(a.batch, -1).float()
        a_0 = torch.randn(a_1.shape, generator=gen, device=dev, dtype=a_1.dtype)
        t = torch.rand(a.batch, generator=gen, device=dev, dtype=a_1.dtype)
        x_t = (1.0 - t[:, None]) * a_0 + t[:, None] * a_1
        target_v = a_1 - a_0

        pred_v = actor.velocity(x_t, t, zs, zg)
        per_sample = (pred_v - target_v).pow(2).mean(-1)

        if value_head is not None and a.beta > 0:
            zs1 = lat.z[idx + S].float()
            with torch.no_grad():
                if hasattr(value_head, 'values'):
                    v1, v2 = value_head.values(zs, zg)
                    nv1, nv2 = value_head.values(zs1, zg)
                    adv = (nv1 + nv2) / 2 - (v1 + v2) / 2
                else:
                    # Fallback for distance/cost heads: lower cost = higher value
                    adv = value_head(zs, zg) - value_head(zs1, zg)
                w = torch.exp(a.beta * adv).clamp(max=a.max_weight)
            loss = (w * per_sample).mean()
        else:
            loss = per_sample.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt.step()
        sched.step()

        if step % a.log_every == 0 or step == 1:
            print(f'step {step:6d}/{a.steps} | fm_loss={loss.item():.4f} | elapsed={time.time()-t0:.1f}s', flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    actor.eval().cpu()
    torch.save(actor, out / 'policy.pt')
    (out / 'meta.json').write_text(json.dumps(vars(a), indent=2))
    print(f'Saved flow policy to {out / "policy.pt"} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
