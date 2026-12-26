"""Train one cost head on the frozen level-1 latents of one H-JEPA seed.

  python train_cost_head.py --latents $HJEPA_HOME/latents/pusht_train --seed 42 \
      --head straight --curv 1 --sigreg 0.01 --out $HJEPA_HOME/heads/straight_c1_s0.01/seed42

Heads:
  straight  MLP h, loss = curv * (1 - cos(h(z_{t+1}) - h(z_t), h(z_{t+2}) - h(z_{t+1})))
                        + sigreg * SIGReg(h(z))          (curv 0 = "SIGReg seul" control)
  qrl       IQE quasimetric, QRL objective (Wang et al. 2023)
  gcivl     goal-conditioned value, sparse reward "goal reached" (OGBench GCIVL)
  hilp      gcivl loss with V(z, g) = -||phi(z) - phi(g)|| (HILP), phi of dimension --out-dim
  crl       contrastive RL, metric critic -||phi(z) - psi(g)||: symmetric InfoNCE, the positive
            is a state k model steps ahead in the trajectory, k ~ Geometric(1 - gamma)
  steps     regression of log(1 + k), k the number of model steps to a later state of the same
            trajectory (k uniform up to --max-steps); GCIVL network, no simulator label
  geo       AntMaze, simulator labels: regression of the shortest-path length in the maze between
            the ant positions of two frames (GCIVL network); --geo-euclid regresses the straight line
  sup       supervised baseline: MLP regressing the standardized simulator factors of
            --sup-query (MSE); the cost is the squared distance between predicted factors
            (--sup-no-yaw: without the cos and sin of the object angle)
  query     h(z, q) with FiLM; positives are the nearest states in the simulator factors of
            query q, negatives the rest of the batch and the same state under another query;
            bidirectional InfoNCE + sigreg * SIGReg (needs latents encoded with --env)
With --chord K the straight loss uses 1 - cos(h(z_{t+1}) - h(z_t), h(z_{t+k}) - h(z_t)),
k uniform in 2..K, instead of two consecutive steps.
One step t -> t+1 is one model step (5 env steps). Logs the effective rank (RankMe) of the
head's output on 10k fixed train states every --log-every steps (metrics.jsonl).
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from cost_heads import CrlHead, GCIVLHead, HilpHead, KnnHead, Level2Head, ProjHead, QRLHead, QueryHead, SlowHead, VFQuasiHead, effective_rank
from cost_heads_data import FRAMESKIP, Latents, load_hjepa
from loss import SIGReg

S = FRAMESKIP


def straight_loss(head, lat, i, a, sigreg, gen=None):
    if a.chord >= 2:  # chord from the current state to a state k steps ahead
        k = torch.randint(2, a.chord + 1, i.shape, generator=gen, device=i.device)
        z = torch.stack([lat.z[i], lat.z[i + S], lat.z[i + k * S]])
        h = head.net(z)
        v0, v1 = h[1] - h[0], h[2] - h[0]
    else:
        z = torch.stack([lat.z[i], lat.z[i + S], lat.z[i + 2 * S]])  # (3, B, D)
        h = head.net(z)
        v0, v1 = h[1] - h[0], h[2] - h[1]
    out = {}
    loss = h.new_zeros(())
    if a.curv > 0:
        ok = (v0.norm(dim=-1) > 1e-6) & (v1.norm(dim=-1) > 1e-6)
        cos = F.cosine_similarity(v0[ok], v1[ok], dim=-1, eps=1e-8)
        out['curv_loss'] = (1 - cos).mean()
        out['cos'] = cos.mean()
        loss = loss + a.curv * out['curv_loss']
    if a.sigreg > 0:
        out['sigreg_loss'] = sigreg(h)
        loss = loss + a.sigreg * out['sigreg_loss']
    return loss, out


def qrl_loss(head, lat, i, a, gen, lam_raw):
    j = torch.randint(0, lat.z.shape[0], i.shape, generator=gen, device=i.device)
    es, es1, eg = head.phi(lat.z[i]), head.phi(lat.z[i + S]), head.phi(lat.z[j])
    d_rand = head.dist_emb(es, eg)
    d_pos = head.dist_emb(es, es1)
    phi = -F.softplus(a.qrl_offset - d_rand, beta=a.qrl_beta)
    viol = F.relu(d_pos - 1).pow(2).mean()
    lam = F.softplus(lam_raw)
    loss = -phi.mean() + lam.detach() * viol
    lam_loss = -lam * (viol.detach() - a.qrl_eps ** 2)
    return loss + lam_loss, {'d_rand': d_rand.mean(), 'd_pos': d_pos.mean(), 'viol': viol, 'lambda': lam}


def sample_goals(lat, i, gen, a):
    """OGBench value-goal sampling: current state, future state of the trajectory, random state."""
    n = i.shape[0]
    u = torch.rand(n, generator=gen, device=i.device)
    # future state: k >= 1 model steps ahead, k ~ Geometric(1 - gamma), clipped to the episode
    geo = torch.distributions.Geometric(probs=torch.full((n,), 1 - a.gamma, device=i.device))
    k = geo.sample().long() + 1
    k_max = (lat.frame_end_t[i] - 1 - i) // S
    traj = i + S * torch.minimum(k, k_max)
    rnd = torch.randint(0, lat.z.shape[0], (n,), generator=gen, device=i.device)
    g = torch.where(u < a.p_cur, i, torch.where(u < a.p_cur + a.p_traj, traj, rnd))
    return g


def expectile(adv, diff, tau):
    w = torch.where(adv >= 0, tau, 1 - tau)
    return (w * diff.pow(2)).mean()


def gcivl_loss(head, target, lat, i, a, gen, rollout_ctx=None):
    g = sample_goals(lat, i, gen, a)
    success = (g == i).float()
    r, m = success - 1.0, 1.0 - success
    zs, zs1, zg = lat.z[i], lat.z[i + S], lat.z[g]
    if rollout_ctx is not None and a.pred_p > 0:
        jepa1, acts, ep_start = rollout_ctx
        from cost_diagnostic import rollout
        k = int(torch.randint(1, a.pred_kmax + 1, (1,), generator=gen, device=i.device))
        mask = (torch.rand(i.shape, generator=gen, device=i.device) < a.pred_p) & (i - S * k >= ep_start[i])
        if mask.any():
            im = i[mask]
            s = im - S * k
            idx = s[:, None] + torch.arange(S * (k + 1), device=i.device)[None]
            pred_pair = rollout(jepa1, lat.z[s], acts[idx].reshape(len(im), k + 1, -1))[:, -2:].float()
            zs = zs.clone()
            zs1 = zs1.clone()
            zs[mask] = pred_pair[:, 0]
            zs1[mask] = pred_pair[:, 1]
    with torch.no_grad():
        nv1, nv2 = target.values(zs1, zg)
        nv = torch.minimum(nv1, nv2)
        q = r + a.gamma * m * nv
        tv1, tv2 = target.values(zs, zg)
        adv = q - (tv1 + tv2) / 2
        q1, q2 = r + a.gamma * m * nv1, r + a.gamma * m * nv2
    v1, v2 = head.values(zs, zg)
    loss = expectile(adv, q1 - v1, a.expectile) + expectile(adv, q2 - v2, a.expectile)
    return loss, {'v': ((v1 + v2) / 2).mean(), 'success_frac': success.mean()}


def crl_loss(head, lat, i, a):
    n = i.shape[0]
    geo = torch.distributions.Geometric(probs=torch.full((n,), 1 - a.gamma, device=i.device))
    k = geo.sample().long() + 1
    k_max = (lat.frame_end_t[i] - 1 - i) // S
    j = i + S * torch.minimum(k, k_max)
    es, eg = head.phi(lat.z[i]), head.psi(lat.z[j])
    logits = -((es[:, None] - eg[None]).pow(2).sum(-1) + 1e-6).sqrt()  # (n, n), positives on the diagonal
    labels = torch.arange(n, device=i.device)
    loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    return loss, {'acc': (logits.argmax(1) == labels).float().mean(), 'd_pos': -logits.diag().mean()}


def steps_loss(head, lat, i, a, gen):
    k_max = ((lat.frame_end_t[i] - 1 - i) // S).clamp(max=a.max_steps)
    k = torch.minimum((torch.rand(i.shape, generator=gen, device=i.device) * (k_max + 1)).long(), k_max)
    v1, v2 = head.values(lat.z[i], lat.z[i + S * k])
    t = -torch.log1p(k.float())  # pair_cost = -(v1 + v2) / 2 estimates log(1 + k)
    loss, info = F.mse_loss(v1, t) + F.mse_loss(v2, t), {'v': ((v1 + v2) / 2).mean(), 'k': k.float().mean()}
    if a.grad_pen > 0:  # idea G: the cost gradient in z on the segment state -> goal has the norm of the mean slope log(1 + k) / ||z - g||
        m = k > 0
        z0, zg = lat.z[i][m].float(), lat.z[i + S * k][m].float()
        al = torch.rand(len(z0), 1, generator=gen, device=i.device)
        zi = (z0 + al * (zg - z0)).requires_grad_(True)
        gz, = torch.autograd.grad(head.pair_cost(zi, zg).sum(), zi, create_graph=True)
        ratio = gz.norm(dim=-1) * (zg - z0).norm(dim=-1) / -t[m]
        pen = (ratio - 1).pow(2).mean()
        info['grad_pen'], info['grad_ratio'] = pen.detach(), ratio.mean().detach()
        loss = loss + a.grad_pen * pen
    return loss, info


def predicted(jepa1, lat, acts, i, k):
    """Latents at raw indices i as the planner sees them: frozen predictor rolled out open-loop
    over k model steps from the encoded latent at i - S * k, with the dataset actions (history 1)."""
    from cost_diagnostic import rollout
    s = i - S * k
    idx = s[:, None] + torch.arange(S * k, device=i.device)[None]
    return rollout(jepa1, lat.z[s], acts[idx].reshape(len(i), k, -1))[:, -1].float()


def expert_left(head, lat, jepa1, acts, ev, kmax):
    """Measure only: what the expert rollout over k model steps (frozen predictor, dataset actions) leaves of the
    cost to its own end frame, for the head and for the latent L2. left = mean cost after the rollout over mean
    cost at the start frame, lower = share of frames whose cost went down."""
    rec, zg = {}, lat.z[ev].float()
    for k in sorted({min(8, kmax), kmax}):
        z0, zp = lat.z[ev - S * k].float(), predicted(jepa1, lat, acts, ev, k)
        for name, c in (('head', head.pair_cost), ('l2', lambda x, y: (x - y).pow(2).sum(-1))):
            rec[f'left_{name}_{k}'] = float(c(zp, zg).mean() / c(z0, zg).mean())
            rec[f'lower_{name}_{k}'] = float((c(zp, zg) < c(z0, zg)).float().mean())
    return rec


# OGBench 'medium' maze (ogbench/locomaze/maze.py), 1 = wall; cell (i, j) is centred at
# x = 4 j - 4, y = 4 i - 4 (maze unit 4, offset 4). Same as the package source (read 2026-12-12); geo_setup
# checks it against the data (share of frames whose xy falls in a wall).
MAZE_MEDIUM = [[1, 1, 1, 1, 1, 1, 1, 1],
               [1, 0, 0, 1, 1, 0, 0, 1],
               [1, 0, 0, 1, 0, 0, 0, 1],
               [1, 1, 0, 0, 0, 1, 1, 1],
               [1, 0, 0, 1, 0, 0, 0, 1],
               [1, 0, 1, 0, 0, 1, 0, 1],
               [1, 0, 0, 0, 1, 0, 0, 1],
               [1, 1, 1, 1, 1, 1, 1, 1]]


def geo_setup(lat, dev, sub=4, unit=4.0):
    """Shortest-path table of the medium maze, in maze cells. Every cell is cut in sub x sub
    sub-cells; moves are 8-connected and never cut a wall corner (Floyd-Warshall).
    Returns (table (n, n), node (N,) sub-cell index of every frame, xy (N, 2) in maze cells)."""
    free = torch.tensor(MAZE_MEDIUM).repeat_interleave(sub, 0).repeat_interleave(sub, 1) == 0
    n_side = free.shape[0]
    idx = torch.full(free.shape, -1, dtype=torch.long)
    idx[free] = torch.arange(int(free.sum()))
    n = int(free.sum())
    d = torch.full((n, n), float('inf'))
    d.fill_diagonal_(0)
    for r, c in free.nonzero().tolist():
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r2, c2 = r + dr, c + dc
            if not (0 <= r2 < n_side and 0 <= c2 < n_side and free[r2, c2]):
                continue
            if dr and dc and not (free[r, c2] and free[r2, c]):
                continue
            w = (dr * dr + dc * dc) ** 0.5 / sub
            d[idx[r, c], idx[r2, c2]] = d[idx[r2, c2], idx[r, c]] = w
    d = d.to(dev)
    for k in range(n):
        d = torch.minimum(d, d[:, k:k + 1] + d[k:k + 1])
    assert torch.isfinite(d).all(), 'the maze is not connected'
    xy = torch.as_tensor(lat.factors['xy'], device=dev).float()
    cell = ((xy + 1.5 * unit) / (unit / sub)).floor().long().clamp(0, n_side - 1)  # (N, 2): column, row
    node = idx.to(dev)[cell[:, 1], cell[:, 0]]
    wall = node < 0
    print(f'geo: {n} free sub-cells, largest distance {float(d.max()):.1f} cells, '
          f'{float(wall.float().mean()):.4f} of the frames in a wall', flush=True)
    # frames per maze cell: a real wall written as free shows up as a free cell without any frame
    grid = torch.tensor(MAZE_MEDIUM)
    big = (cell // sub).cpu()
    share = torch.bincount(big[:, 1] * len(grid) + big[:, 0], minlength=grid.numel()).view(grid.shape).float()
    share = 100 * share / share.sum()
    empty = [(r, c) for r, c in (grid == 0).nonzero().tolist() if share[r, c] == 0]
    print(f'geo: free cells (i, j) without any frame: {empty or "none"}', flush=True)
    print('geo: % of the frames per cell (rows i, columns j, walls in brackets)\n' + '\n'.join(
        ' '.join(f'[{v:4.1f}]' if g else f' {v:4.1f} ' for v, g in zip(rv, rg))
        for rv, rg in zip(share.tolist(), grid.tolist())), flush=True)
    assert wall.float().mean() < 0.05, 'xy does not match the medium maze map'
    if wall.any():  # a frame in a wall sub-cell takes the nearest free one
        centre = (free.nonzero().float().flip(1).to(dev) + 0.5) * (unit / sub) - 1.5 * unit  # (n, 2) x, y
        node[wall] = torch.cdist(xy[wall], centre).argmin(1)
    return d, node, xy / unit


def geo_loss(head, lat, i, a, gen, geo):
    """Regression of the shortest-path length between the ant positions of two frames (idea E).
    Half of the pairs come from the same trajectory (up to --max-steps model steps ahead), half
    are any two frames of the set. --geo-euclid: straight-line distance instead (control)."""
    table, node, xy = geo
    k_max = ((lat.frame_end_t[i] - 1 - i) // S).clamp(max=a.max_steps)
    k = torch.minimum((torch.rand(i.shape, generator=gen, device=i.device) * (k_max + 1)).long(), k_max)
    rnd = torch.randint(0, lat.z.shape[0], i.shape, generator=gen, device=i.device)
    j = torch.where(torch.rand(i.shape, generator=gen, device=i.device) < 0.5, i + S * k, rnd)
    eu = (xy[i] - xy[j]).norm(dim=-1)
    sp = torch.maximum(eu, table[node[i], node[j]])  # the straight line is exact inside a cell, a lower bound elsewhere
    t = eu if a.geo_euclid else sp
    v1, v2 = head.values(lat.z[i], lat.z[j])
    return F.mse_loss(v1, -t) + F.mse_loss(v2, -t), {'v': ((v1 + v2) / 2).mean(), 'dist': t.mean(),
                                                     'geo_minus_euclid': (sp - eu).mean()}


def slow_basis(lat, dev, n=200000, lag=1, err=None, variant='slow'):
    """No label: (D, D) basis of the latent, columns sorted from the slowest direction to the
    fastest (linear slow feature analysis): the latent is whitened, then rotated on the eigenvectors
    of the covariance of its change over lag model steps. Own generator, the training is unchanged."""
    i = lat.sample_starts(n, lag, torch.Generator(device=dev).manual_seed(3), dev)
    z, dz = lat.z[i].double(), (lat.z[i + S * lag] - lat.z[i]).double()
    z = z - z.mean(0)
    ev, u = torch.linalg.eigh(z.T @ z / n)
    white = u / ev.clamp_min(1e-6 * ev.max()).sqrt()
    dw = dz @ white
    c = dw.T @ dw / n
    if err is not None:  # --slow-pred-k: a direction the frozen predictor gets wrong counts as fast
        ew = err.double() @ white
        c = c + ew.T @ ew / len(err)
    if variant == 'rand':  # --slow-variant rand: whitened, random rotation instead of the slow one
        r = torch.randn(c.shape, generator=torch.Generator().manual_seed(5), dtype=c.dtype).to(c.device)
        return (white @ torch.linalg.qr(r)[0]).float()
    b = white @ torch.linalg.eigh(c)[1]  # eigh sorts ascending: slowest first
    if variant == 'ortho':  # --slow-variant ortho: same nested subspaces, orthonormal in the raw latent (no whitening)
        b = torch.linalg.qr(b)[0]
    return b.float()


def maze_check(head, lat, geo, i, j, slow=None):
    """Measure only, never in a loss: rank correlation between a cost and the shortest-path length
    of the maze over fixed pairs of frames (i, j), over all pairs and over the pairs further than
    4 cells; the same for the latent L2 and, with slow (slow_basis), for the L2 restricted to the
    2, 4, 8 and 32 slowest directions of the latent. Reads the simulator xy, the costs do not."""
    table, node, xy = geo
    sp = torch.maximum((xy[i] - xy[j]).norm(dim=-1), table[node[i], node[j]])
    far = sp > 4
    rk = lambda x: x.argsort().argsort().float()
    out = {'maze_far_share': float(far.float().mean())}
    costs = [('head', head.pair_cost(lat.z[i], lat.z[j])), ('l2', (lat.z[i] - lat.z[j]).pow(2).sum(-1))]
    if slow is not None:
        e = (lat.z[i] - lat.z[j]) @ slow
        costs += [(f'slow{d}', e[:, :d].pow(2).sum(-1)) for d in (2, 4, 8, 32)]
    for name, c in costs:
        c = c.float().reshape(-1)
        out[f'maze_rank_{name}'] = float(torch.corrcoef(torch.stack([rk(c), rk(sp)]))[0, 1])
        out[f'maze_rank_{name}_far'] = float(torch.corrcoef(torch.stack([rk(c[far]), rk(sp[far])]))[0, 1])
    return out


def query_factors(lat, dev):
    """Factor matrices of the three queries (object, agent, everything): positions are
    standardized, the cos and sin of the object angle are kept as they are."""
    assert lat.factors, 'no simulator factors: encode the train set with encode_latents.py --env'
    if 'xy' in lat.factors:  # AntMaze: one factor, the same under the three queries
        xy = torch.as_tensor(lat.factors['xy'], device=dev)
        return [(xy - xy.mean(0)) / (xy.std(0) + 1e-6)] * 3
    obj = torch.as_tensor(lat.factors['objet'], device=dev)
    ag = torch.as_tensor(lat.factors['agent'], device=dev)
    pos = obj[:, :-2]
    obj = torch.cat([(pos - pos.mean(0)) / (pos.std(0) + 1e-6), obj[:, -2:]], 1)
    ag = (ag - ag.mean(0)) / (ag.std(0) + 1e-6)
    return [obj, ag, torch.cat([obj, ag], 1)]


def query_loss(head, lat, i, a, gen, sigreg, fq):
    n, dev = i.shape[0], i.device
    pool = torch.randint(0, lat.z.shape[0], (a.query_pool,), generator=gen, device=dev)
    if a.no_query:
        q = torch.full((n,), 2, device=dev)
    else:
        q = torch.randint(0, 3, (n,), generator=gen, device=dev)
    pos = torch.empty_like(i)
    for k in range(3):
        m = q == k
        if m.any():
            d = torch.cdist(fq[k][i[m]], fq[k][pool])
            d[i[m][:, None] == pool[None]] = float('inf')
            pos[m] = pool[d.argmin(1)]
    u, v = head.encode(lat.z[i], q), head.encode(lat.z[pos], q)
    un, vn = F.normalize(u, dim=-1), F.normalize(v, dim=-1)
    logits = un @ vn.T / a.temp
    labels = torch.arange(n, device=dev)
    if a.no_query:
        nce = F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    else:  # extra negative: the same state under another query
        q2 = (q + torch.randint(1, 3, (n,), generator=gen, device=dev)) % 3
        wn = F.normalize(head.encode(lat.z[i], q2), dim=-1)
        extra = (un * wn).sum(-1, keepdim=True) / a.temp
        nce = F.cross_entropy(torch.cat([logits, extra], 1), labels) + F.cross_entropy(logits.T, labels)
    out = {'nce_loss': nce}
    loss = nce
    if a.sigreg > 0:
        out['sigreg_loss'] = sigreg(u.unsqueeze(0))
        loss = loss + a.sigreg * out['sigreg_loss']
    return loss, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--latents', required=True)
    p.add_argument('--seed', type=int, required=True, help='model seed (selects the latents)')
    p.add_argument('--head', choices=['straight', 'qrl', 'gcivl', 'hilp', 'vf_quasi', 'query', 'sup', 'crl', 'steps', 'geo', 'slow', 'knn'], required=True)
    p.add_argument('--knn-lam', type=float, default=1.0,
                   help='knn: weight of the squared distance to the nearest latent of the bank, added to the L2')
    p.add_argument('--knn-bank', type=int, default=10000,
                   help='knn: number of encoded train latents kept in the bank (drawn with a fixed seed)')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--log-every', type=int, default=1000)
    p.add_argument('--train-seed', type=int, default=0)
    p.add_argument('--out-dim', type=int, default=128)
    p.add_argument('--curv', type=float, default=1.0)
    p.add_argument('--sigreg', type=float, default=0.0)
    p.add_argument('--chord', type=int, default=0,
                   help='straight: chord variant up to K steps (0 = consecutive)')
    p.add_argument('--query-pool', type=int, default=8192,
                   help='query: candidates searched for the positive')
    p.add_argument('--temp', type=float, default=0.07, help='query: InfoNCE temperature')
    p.add_argument('--sup-query', type=int, default=2,
                   help='sup: regressed factors, 0 object, 1 agent, 2 everything')
    p.add_argument('--sup-agent-weight', type=float, default=1.0,
                   help='sup with --sup-query 2: weight of the agent factors in the regressed target')
    p.add_argument('--sup-no-yaw', action='store_true',
                   help='sup, Push-T and Cube: drop the cos and sin of the object angle from the regressed target')
    p.add_argument('--max-steps', type=int, default=100, help='steps: largest k (model steps)')
    p.add_argument('--grad-pen', type=float, default=0.0,
                   help='steps: weight of a penalty on the norm of the cost gradient in z at a point drawn on the '
                        'segment state -> goal, target log(1 + k) / ||z - g|| (0 = off, loss and draws unchanged)')
    p.add_argument('--pred-p', type=float, default=0.0,
                   help='sup: share of the input latents replaced by a rollout of the frozen predictor '
                        '(k model steps, k uniform in 1..--pred-kmax, one k per batch); needs --ckpt')
    p.add_argument('--pred-kmax', type=int, default=15)
    p.add_argument('--pred-check', action='store_true',
                   help='sup: log mse_pred_kmax, mse_pred_8 and mse_enc as --pred-p does, training unchanged; any head: '
                        'log left_*/lower_* (cost left by the expert rollout over 8 and --pred-kmax model steps)')
    p.add_argument('--col-check', action='store_true',
                   help='sup with --pred-check: also log per regressed column target_var, cost_start (cost between '
                        'the encoded latents of a frame and of the frame --pred-kmax model steps earlier) and '
                        'cost_expert (same goal, latent predicted with the dataset actions); measure only')
    p.add_argument('--col-move', type=float, default=0.0,
                   help='--col-check: when > 0, also log move_share and mse_pred_kmax_mob, cost_start_mob, cost_expert_mob, '
                        'l2_start_mob, l2_expert_mob on the segments whose object moves more than this (raw units) '
                        'between start and goal, with l2_start and l2_expert on all segments; measure only')
    p.add_argument('--geo-euclid', action='store_true',
                   help='geo: control, regress the straight-line distance between positions')
    p.add_argument('--maze-check', action='store_true',
                   help='AntMaze, any head: log the rank correlation of the cost and of the latent L2 with '
                        'the shortest-path length over 8192 fixed pairs (measure only, no effect on training)')
    p.add_argument('--no-query', action='store_true',
                   help='query: control, always the query "everything"')
    p.add_argument('--qrl-offset', type=float, default=50.0)
    p.add_argument('--qrl-beta', type=float, default=0.1)
    p.add_argument('--qrl-eps', type=float, default=0.25)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--expectile', type=float, default=0.9)
    p.add_argument('--tau', type=float, default=0.005)
    p.add_argument('--p-cur', type=float, default=0.2)
    p.add_argument('--p-traj', type=float, default=0.5)
    p.add_argument('--device', default='cuda')
    p.add_argument('--maze-slow', action='store_true',
                   help='with --maze-check: the same rank correlation for the L2 restricted to the 2, 4, 8 and '
                        '32 slowest linear directions of the latent (no label, measure only)')
    p.add_argument('--slow-lag', type=int, default=1,
                   help='slow and --maze-slow: model steps between the two latents whose change defines slowness')
    p.add_argument('--slow-pred-k', type=int, default=0,
                   help='slow: add to the covariance of the change that of the error of the frozen predictor after '
                        'this many model steps (no label, needs --ckpt); 0 = encoded latents only')
    p.add_argument('--slow-variant', choices=['slow', 'rand', 'ortho'], default='slow',
                   help='slow ablations: rand = whitened latent, random directions instead of the slowest; '
                        'ortho = the same slowest subspace without whitening (orthonormal in the raw latent)')
    p.add_argument('--level2', action='store_true',
                   help='train on level-2 latents E2(z) (E2 frozen level-2 encoder of --ckpt)')
    p.add_argument('--ckpt', default=None, help='H-JEPA checkpoint of this seed (for --level2)')
    a = p.parse_args()

    dev = a.device
    torch.manual_seed(a.train_seed)
    gen = torch.Generator(device=dev).manual_seed(a.train_seed)
    lat = Latents(a.latents, a.seed).to(dev)
    if a.level2:
        hjepa = load_hjepa(a.ckpt, dev)
        e2 = Level2Head(hjepa.jepas[1]).eval()
        with torch.no_grad():
            lat.z = torch.cat([e2.embed(lat.z[k:k + 65536]).float()
                               for k in range(0, lat.z.shape[0], 65536)])
        del hjepa, e2
        print('level-2 latents', tuple(lat.z.shape), flush=True)
    D = lat.z.shape[1]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1))

    target, lam_raw, sigreg, fq = None, None, None, None
    if a.head == 'straight':
        head = ProjHead(D, 512, a.out_dim)
        sigreg = SIGReg().to(dev)
    elif a.head == 'query':
        head = QueryHead(D, 512, query=2 if a.no_query else 0)
        sigreg = SIGReg().to(dev)
        fq = query_factors(lat, dev)
    elif a.head == 'sup':  # supervised baseline: regress the simulator factors, cost = L2 between them
        fq = query_factors(lat, dev)
        assert not a.col_check or a.pred_check or a.pred_p > 0, '--col-check needs --pred-check'
        if a.sup_no_yaw:  # the target keeps the object position only (and the agent under --sup-query 2)
            assert 'xy' not in lat.factors
            fq[0] = fq[0][:, :-2]
            fq[2] = torch.cat([fq[0], fq[1]], 1)
        if a.sup_agent_weight != 1.0:  # the cost then weighs the agent factors by the square
            assert a.sup_query == 2 and 'xy' not in lat.factors
            fq[2] = fq[2].clone()
            fq[2][:, -fq[1].shape[1]:] *= a.sup_agent_weight
        head = ProjHead(D, 512, fq[a.sup_query].shape[1])
    elif a.head == 'qrl':
        head = QRLHead(D)
        lam_raw = torch.nn.Parameter(torch.zeros((), device=dev))
    elif a.head == 'hilp':
        head = HilpHead(D, 512, a.out_dim)
    elif a.head == 'vf_quasi':
        head = VFQuasiHead(D, 512)
    elif a.head == 'crl':
        head = CrlHead(D, 512, a.out_dim)
    elif a.head == 'slow':  # fixed projection on the --out-dim slowest directions, nothing to train
        head = None  # built below, once the frozen predictor is loaded (--slow-pred-k)
    elif a.head == 'knn':  # L2 + distance to a bank of encoded train latents, nothing to train
        head = KnnHead(lat.z[torch.randperm(lat.z.shape[0], generator=torch.Generator().manual_seed(0))[:a.knn_bank].to(dev)], a.knn_lam)
    else:
        head = GCIVLHead(D)
    rollout_ctx = None
    if a.pred_check or (a.head in ('sup', 'slow', 'gcivl', 'hilp', 'vf_quasi') and (a.pred_p > 0 or a.slow_pred_k > 0)):  # frozen predictor and normalized actions, as cost_diagnostic.py
        import numpy as np
        from cost_heads_data import action_stats
        jepa1 = load_hjepa(a.ckpt, dev).jepas[0]
        amean, astd = action_stats(a.ckpt)
        raw = np.load(Path(a.latents) / 'meta.npz')['action']
        acts = torch.as_tensor(np.nan_to_num((raw - amean) / astd), device=dev)
        ep_start = torch.as_tensor(lat.frame_ep_start, device=dev)
        rollout_ctx = (jepa1, acts, ep_start)
        # fixed frames of the offline measure, drawn once: the log lines are comparable
        ev = torch.randperm(lat.z.shape[0], generator=torch.Generator().manual_seed(1))[:4096].to(dev)
        ev = ev[ev - S * a.pred_kmax >= ep_start[ev]]
    if a.head == 'slow':
        err = None
        if a.slow_pred_k > 0:  # error of the frozen predictor after k model steps, on frames outside the measure
            fi = torch.randperm(lat.z.shape[0], generator=torch.Generator().manual_seed(4))[:20000].to(dev)
            fi = fi[(fi - S * a.slow_pred_k >= ep_start[fi]) & ~torch.isin(fi, ev)]
            with torch.no_grad():
                err = torch.cat([predicted(jepa1, lat, acts, fi[b:b + 4096], a.slow_pred_k) - lat.z[fi[b:b + 4096]].float()
                                 for b in range(0, len(fi), 4096)])
        head = SlowHead(slow_basis(lat, dev, lag=a.slow_lag, err=err, variant=a.slow_variant)[:, :a.out_dim])
    geo = geo_setup(lat, dev) if a.head == 'geo' or a.maze_check else None
    if a.maze_check:  # fixed pairs, own generator: the training draws are unchanged
        mi, mj = torch.randint(0, lat.z.shape[0], (2, 8192), generator=torch.Generator().manual_seed(2)).to(dev)
        slow = slow_basis(lat, dev, lag=a.slow_lag) if a.maze_slow else None
    head = head.to(dev)
    if a.head in ('slow', 'knn'):  # one log line (the head is its own measure), then the head is saved
        rec = {'step': 0, 'embed_dim': a.out_dim}
        if a.maze_check:
            with torch.no_grad():
                rec.update(maze_check(head, lat, geo, mi, mj, slow))
        if a.pred_check and len(ev):  # measure only: what the expert rollout over k model steps leaves of the cost to its own end frame
            with torch.no_grad():
                rec.update(expert_left(head, lat, jepa1, acts, ev, a.pred_kmax))
        (out / 'metrics.jsonl').write_text(json.dumps(rec) + '\n')
        print(rec, flush=True)
        head.on_level2 = a.level2
        torch.save(head.cpu(), out / 'head.pt')
        print('saved', out / 'head.pt')
        return
    params = list(head.parameters()) + ([lam_raw] if lam_raw is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    if a.head in ('gcivl', 'hilp', 'vf_quasi'):
        target = copy.deepcopy(head).requires_grad_(False)

    rank_idx = torch.randperm(lat.z.shape[0], generator=torch.Generator().manual_seed(0))[:10000].to(dev)
    min_future = max(2, a.chord) if a.head == 'straight' else 1
    log = open(out / 'metrics.jsonl', 'w')
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = lat.sample_starts(a.batch, min_future, gen, dev)
        if a.head == 'straight':
            loss, info = straight_loss(head, lat, i, a, sigreg, gen)
        elif a.head == 'query':
            loss, info = query_loss(head, lat, i, a, gen, sigreg, fq)
        elif a.head == 'sup':
            zin = lat.z[i]
            if a.pred_p > 0:
                k = int(torch.randint(1, a.pred_kmax + 1, (1,), generator=gen, device=dev))
                m = (torch.rand(i.shape, generator=gen, device=dev) < a.pred_p) & (i - S * k >= ep_start[i])
                if m.any():  # an empty mask (small --pred-p) would roll out an empty batch
                    zin = zin.clone()
                    zin[m] = predicted(jepa1, lat, acts, i[m], k)
            loss, info = F.mse_loss(head.net(zin), fq[a.sup_query][i]), {}
        elif a.head == 'qrl':
            loss, info = qrl_loss(head, lat, i, a, gen, lam_raw)
        elif a.head == 'crl':
            loss, info = crl_loss(head, lat, i, a)
        elif a.head == 'steps':
            loss, info = steps_loss(head, lat, i, a, gen)
        elif a.head == 'geo':
            loss, info = geo_loss(head, lat, i, a, gen, geo)
        else:
            loss, info = gcivl_loss(head, target, lat, i, a, gen, rollout_ctx=rollout_ctx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        if target is not None:
            with torch.no_grad():
                for pt, ph in zip(target.parameters(), head.parameters()):
                    pt.lerp_(ph, a.tau)
        if step % a.log_every == 0 or step == a.steps:
            rec = {'step': step, 'loss': float(loss), **{k: float(v) for k, v in info.items()},
                   'time_min': (time.time() - t0) / 60}
            head.eval()
            with torch.no_grad():
                e = head.embed(lat.z[rank_idx])
                if e is not None:
                    rec['effective_rank'] = effective_rank(e)
                    rec['embed_dim'] = int(e.shape[-1])
                if a.maze_check:
                    rec.update(maze_check(head, lat, geo, mi, mj, slow))
                if a.pred_check and len(ev):  # any head: same measure as the slow head
                    rec.update(expert_left(head, lat, jepa1, acts, ev, a.pred_kmax))
                if a.head == 'sup' and (a.pred_p > 0 or a.pred_check) and len(ev):  # per-factor MSE, predicted at kmax against encoded
                    j = ev
                    t = fq[a.sup_query][j]
                    rec['mse_pred_kmax'] = (head.net(predicted(jepa1, lat, acts, j, a.pred_kmax)) - t).pow(2).mean(0).tolist()
                    if a.pred_kmax > 8:  # same frames, 8 predicted steps: where the probe still reads the block
                        rec['mse_pred_8'] = (head.net(predicted(jepa1, lat, acts, j, 8)) - t).pow(2).mean(0).tolist()
                    rec['mse_enc'] = (head.net(lat.z[j]) - t).pow(2).mean(0).tolist()
                    if a.col_check:  # per column: target variance, cost to the goal kmax steps ahead from the start and after the expert rollout
                        hg = head.net(lat.z[j])
                        rec['target_var'] = t.var(0).tolist()
                        # raw std of every simulator factor: converts a success tolerance in metres into a standardized cost
                        rec['factor_std'] = {k: torch.as_tensor(v).float().std(0).tolist() for k, v in lat.factors.items()}
                        rec['cost_start'] = (head.net(lat.z[j - S * a.pred_kmax]) - hg).pow(2).mean(0).tolist()
                        rec['cost_expert'] = (head.net(predicted(jepa1, lat, acts, j, a.pred_kmax)) - hg).pow(2).mean(0).tolist()
                        if a.col_move > 0 and 'objet' in lat.factors:  # same measures where the object has to be carried
                            ob = torch.as_tensor(lat.factors['objet'], device=dev).float()[:, :-2]
                            j0 = j - S * a.pred_kmax
                            mob = (ob[j] - ob[j0]).norm(dim=1) > a.col_move
                            zp = predicted(jepa1, lat, acts, j, a.pred_kmax)
                            rec['move_share'], rec['move_n'] = float(mob.float().mean()), int(mob.sum())
                            rec['l2_start'] = float((lat.z[j0] - lat.z[j]).pow(2).sum(-1).mean())
                            rec['l2_expert'] = float((zp - lat.z[j]).pow(2).sum(-1).mean())
                            if mob.any():
                                rec['mse_pred_kmax_mob'] = (head.net(zp[mob]) - t[mob]).pow(2).mean(0).tolist()
                                rec['cost_start_mob'] = (head.net(lat.z[j0[mob]]) - hg[mob]).pow(2).mean(0).tolist()
                                rec['cost_expert_mob'] = (head.net(zp[mob]) - hg[mob]).pow(2).mean(0).tolist()
                                rec['l2_start_mob'] = float((lat.z[j0[mob]] - lat.z[j[mob]]).pow(2).sum(-1).mean())
                                rec['l2_expert_mob'] = float((zp[mob] - lat.z[j[mob]]).pow(2).sum(-1).mean())
            head.train()
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(rec, flush=True)
    head.eval()
    head.on_level2 = a.level2  # build_head wraps it with the level-2 encoder
    torch.save(head.cpu(), out / 'head.pt')
    print('saved', out / 'head.pt')


if __name__ == '__main__':
    main()
