"""Standalone Rank-N-Contrast (Zha et al., NeurIPS 2023, arXiv:2210.01189) trainer for a
non-RL task-relevant projector p_phi on frozen JEPA latents.

Saves a standard ProjHead (head.pt) so planning cost is ||p_phi(z_hat_t) - p_phi(z_g)||_2^2
directly usable by job.sh plan (both GD and CEM).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/basile.terver/H-JEPA-psc/code/h_jepa")
from cost_heads import ProjHead, effective_rank
from cost_heads_data import Latents
from train_cost_head import query_factors


def rnc_loss(feats: torch.Tensor, labels: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    """Rank-N-Contrast loss (Zha et al., 2023) using L2 distance in projector space."""
    # feats: (B, d), labels: (B, k)
    B = feats.shape[0]
    d_feat = torch.cdist(feats, feats, p=2)  # (B, B)
    d_lbl = torch.cdist(labels, labels, p=2)  # (B, B)
    logits = -d_feat / temp  # higher = closer in projector space

    # Mask out self-pairs (diagonal)
    eye = torch.eye(B, dtype=torch.bool, device=feats.device)
    # For each anchor i and positive j != i, denominator includes all k != i with d_lbl[i, k] >= d_lbl[i, j]
    # Vectorized via sorting each row by d_lbl descending -> cumulative logsumexp!
    d_lbl_masked = d_lbl.masked_fill(eye, -1.0)
    order = d_lbl_masked.argsort(dim=1, descending=True)  # (B, B): farthest first, self last
    logits_sorted = logits.gather(1, order)[:, :-1]  # drop self (last col): (B, B-1)
    # Running logsumexp over k with d_lbl >= d_lbl[i, j]
    log_denom = torch.logcumsumexp(logits_sorted, dim=1)  # (B, B-1)
    loss = -(logits_sorted - log_denom).mean()
    return loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latents", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--query", type=int, default=2, help="0=object, 1=agent, 2=everything")
    p.add_argument("--out-dim", type=int, default=32)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.train_seed)
    gen = torch.Generator(device=dev).manual_seed(a.train_seed)

    lat = Latents(a.latents, a.seed).to(dev)
    fq = query_factors(lat, dev)
    y = fq[a.query].float()
    D = lat.z.shape[1]

    head = ProjHead(D, 512, a.out_dim).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4, fused=True)
    rank_idx = torch.randperm(lat.z.shape[0], generator=torch.Generator().manual_seed(0))[:10000].to(dev)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = torch.randint(0, lat.z.shape[0], (a.batch,), generator=gen, device=dev)
        feats = head.net(lat.z[i].float())
        loss = rnc_loss(feats, y[i], temp=a.temp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
        opt.step()
        if step % 2000 == 0 or step == a.steps:
            head.eval()
            with torch.inference_mode():
                er = effective_rank(head.net(lat.z[rank_idx].float()))
            head.train()
            print({"step": step, "rnc_loss": round(float(loss), 4), "eff_rank": round(er, 2), "min": round((time.time() - t0) / 60, 2)}, flush=True)

    head.eval()
    head.on_level2 = False
    torch.save(head.cpu(), out / "head.pt")
    print("saved", out / "head.pt", flush=True)


if __name__ == "__main__":
    main()
