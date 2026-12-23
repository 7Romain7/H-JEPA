"""Train a model-free GCRL policy (GCBC, GCIVL-AWR, or HILP-AWR) on frozen level-1 latents.

  # GCBC (beta = 0, no value head):
  python train_gcrl_policy.py --latents $HJEPA_HOME/latents/ant_lewm_train --seed 42 \
      --ckpt $CKPT --beta 0 --out $HJEPA_HOME/ant_lewm/policies/gcbc/seed42

  # HILP-AWR / GCIVL-AWR (using an already-trained value head head.pt):
  python train_gcrl_policy.py --latents $HJEPA_HOME/latents/ant_lewm_train --seed 42 \
      --ckpt $CKPT --value-head $HJEPA_HOME/ant_lewm/heads/hilp_g95/seed42/head.pt \
      --beta 3.0 --gamma 0.95 --out $HJEPA_HOME/ant_lewm/policies/awr_hilp_b3/seed42

Predicts a 5-step normalized action chunk (matching FRAMESKIP=5 of the world model and
planner), trained with OGBench-style trajectory goal sampling k ~ Geometric(1 - gamma)
and Advantage-Weighted Regression (AWR): w = exp(beta * (V(z_{t+1}, g) - V(z_t, g))).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cost_heads_data import FRAMESKIP, Latents, action_stats
from gcrl_policy import LatentActor

S = FRAMESKIP


def _sample_geom(n: int, gamma: float, gen, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device).clamp_min(1e-7)
    return torch.floor(torch.log(u) / math.log(gamma)).long() + 1


def awr_loss(
    actor: LatentActor,
    value_head,
    lat: Latents,
    acts: torch.Tensor,
    i: torch.Tensor,
    *,
    gamma: float,
    beta: float,
    max_weight: float,
    gen,
):
    n, dev = i.shape[0], i.device
    k = _sample_geom(n, gamma, gen, dev)
    k_max = (lat.frame_end_t[i] - 1 - i) // S
    g = i + S * torch.minimum(k, k_max)

    zs, zg = lat.z[i].float(), lat.z[g].float()
    # Normalized action chunk of length S starting at raw frame i (matches planner action_block=5)
    a_idx = i[:, None] + torch.arange(S, device=dev)[None]
    a_target = acts[a_idx].reshape(n, -1).float()

    pred = actor(zs, zg)
    per_sample_mse = (pred - a_target).pow(2).mean(-1)

    info = {'mse': per_sample_mse.mean()}
    if value_head is None or beta <= 0.0:
        return per_sample_mse.mean(), info

    zs1 = lat.z[i + S].float()
    with torch.no_grad():
        v1, v2 = value_head.values(zs, zg)
        nv1, nv2 = value_head.values(zs1, zg)
        adv = (nv1 + nv2) / 2 - (v1 + v2) / 2
        w = torch.exp(beta * adv).clamp(max=max_weight)
    info.update({
        'adv_mean': adv.mean(),
        'adv_std': adv.std(),
        'w_mean': w.mean(),
        'w_max': w.max(),
        'w_clip_frac': (w >= max_weight).float().mean(),
    })
    return (w * per_sample_mse).mean(), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--latents', required=True)
    p.add_argument('--seed', type=int, required=True, help='model seed (selects the latents)')
    p.add_argument('--ckpt', required=True, help='H-JEPA checkpoint (for action normalizer stats)')
    p.add_argument('--value-head', default=None,
                   help='path to a trained GCIVLHead or HilpHead (omit or set --beta 0 for GCBC)')
    p.add_argument('--beta', type=float, default=3.0,
                   help='AWR inverse temperature (0 = plain GCBC)')
    p.add_argument('--max-weight', type=float, default=100.0, help='AWR weight clamp')
    p.add_argument('--gamma', type=float, default=0.95,
                   help='discount for geometric future goal sampling k ~ Geom(1 - gamma)')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--steps', type=int, default=50000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--log-every', type=int, default=2000)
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
        assert hasattr(value_head, 'values'), (
            f'value head {type(value_head).__name__} must implement .values(z, g) (GCIVLHead or HilpHead)'
        )

    D = lat.z.shape[1]
    chunk_dim = S * acts.shape[1]
    actor = LatentActor(D, chunk_dim, hidden=a.hidden, depth=a.depth, action_block=S).to(dev)
    opt = torch.optim.AdamW(
        actor.parameters(),
        lr=a.lr,
        weight_decay=1e-4,
        fused=str(dev).startswith('cuda') and torch.cuda.get_device_capability(dev)[0] >= 7,
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1))

    log = open(out / 'metrics.jsonl', 'w')
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = lat.sample_starts(a.batch, 1, gen, dev)
        loss, info = awr_loss(
            actor,
            value_head,
            lat,
            acts,
            i,
            gamma=a.gamma,
            beta=a.beta,
            max_weight=a.max_weight,
            gen=gen,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt.step()
        if step % a.log_every == 0 or step == a.steps:
            rec = {
                'step': step,
                'loss': float(loss),
                **{k: float(v) for k, v in info.items()},
                'time_min': (time.time() - t0) / 60,
            }
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(rec, flush=True)

    actor.eval()
    torch.save(actor.cpu(), out / 'policy.pt')
    print('saved', out / 'policy.pt')


if __name__ == '__main__':
    main()
