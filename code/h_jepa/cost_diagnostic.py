"""Offline diagnostic of planning costs (step 2), no planning.

On held-out expert trajectories (pusht_expert_val.h5), for every segment of
--goal-steps model steps (goal = last frame of the segment, 75 env steps = the planning
tasks' goal offset), and for every cost c(z, z_goal):
  - Spearman correlation between c and the true number of model steps left to the goal,
    per segment (mean, std) and pooled over all segments;
  - monotonicity: fraction of consecutive steps where c decreases along the segment;
on encoded latents z_t = E(o_t) (t = 0 .. N-1) and on latents predicted by the level-1
predictor rolled out open-loop from z_0 with the expert actions (t = 1 .. N), history 1
as in planning. The goal is always encoded. Also the effective rank (RankMe) of the space
the cost is measured in, on 10k train states.

  python cost_diagnostic.py --ckpt-dir $HJEPA_HOME/ckpts/pusht/pusht_hjepa_l2 --seed 42 \
      --val-h5 $HJEPA_HOME/pusht_expert_val.h5 --rank-latents $HJEPA_HOME/latents/pusht_train \
      --head L2=l2 --head level2=level2 --head straight=/path/head.pt --out diag_seed42.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from cost_heads import build_head, effective_rank
from cost_heads_data import (FRAMESKIP, action_stats, encode_frames, load_hjepa, read_episodes,
                             read_factors)


def segments(ep_off, ep_len, n_steps, stride):
    starts = []
    for o, n in zip(ep_off, ep_len):
        last = o + n - 1 - FRAMESKIP * n_steps
        starts += list(range(o, last + 1, stride))
    return np.asarray(starts, dtype=np.int64)


@torch.no_grad()
def rollout(jepa1, z0, acts):
    """z0 (n, D), acts (n, T, A) -> predicted (n, T, D) for steps 1..T, history 1."""
    z, preds = z0[:, None], []
    for k in range(acts.shape[1]):
        a_emb = jepa1.action_embed(acts[:, k:k + 1])
        z = jepa1.predict(z, a_emb)[:, -1:]
        preds.append(z[:, 0])
    return torch.stack(preds, 1)


def metrics(cost, remaining):
    """cost (n, T), remaining (T,) decreasing -> Spearman (mean, std, pooled), monotonicity."""
    rhos = []
    for c in cost:
        if np.ptp(c) == 0:
            continue
        rhos.append(spearmanr(c, remaining).statistic)
    pooled = spearmanr(cost.reshape(-1), np.tile(remaining, len(cost))).statistic
    mono = float((np.diff(cost, axis=1) < 0).mean())
    return {'spearman_mean': float(np.nanmean(rhos)), 'spearman_std': float(np.nanstd(rhos)),
            'spearman_pooled': float(pooled), 'monotonicity': mono, 'n_segments': len(rhos)}


def action_grad(head, a0, z_end, goal, g_l2):
    """Gradient of the terminal cost c(zhat_T, goal) w.r.t. the action sequence a0, compared
    with the gradient g_l2 of the L2 cost at the same point (what the GD planner follows)."""
    c = head.pair_cost(z_end, goal).float()
    g = torch.autograd.grad(c.sum(), a0, retain_graph=True)[0].flatten(1).float()
    n, n_l2 = g.norm(dim=1), g_l2.norm(dim=1)
    cos = torch.nn.functional.cosine_similarity(g, g_l2, dim=1)
    return {'cost_abs_median': float(c.abs().median()), 'grad_norm_median': float(n.median()),
            'grad_norm_ratio_l2_median': float((n / n_l2.clamp_min(1e-12)).median()),
            'grad_cos_l2_mean': float(cos.mean()), 'grad_cos_l2_median': float(cos.median()),
            'grad_cos_l2_frac_negative': float((cos < 0).float().mean())}


def knn_after_opt(head, jepa1, z0, goal, a_init, bank, steps, probe=None):
    """Descend the terminal cost w.r.t. the actions as the GD planner does (AdamW, lr 0.05, one
    candidate per segment, no clipping), then measure how far the final predicted latent is from
    its nearest neighbour in a bank of encoded train latents, and from the goal in L2."""
    act = a_init.detach().clone().requires_grad_(True)
    opt = torch.optim.AdamW([act], lr=0.05)
    for _ in range(steps):
        z_end = rollout.__wrapped__(jepa1, z0, act)[:, -1:]
        (g,) = torch.autograd.grad(head.pair_cost(z_end, goal).sum(), act)
        act.grad = g
        opt.step()
    with torch.no_grad():
        z_end = rollout(jepa1, z0, act)[:, -1]
        d = torch.cdist(z_end.float(), bank.float()).min(1).values
        r = {'knn_median': float(d.median()),
             'l2_to_goal_median': float((z_end - goal[:, 0]).pow(2).sum(-1).median()),
             'action_abs_median': float(act.abs().median()),
             'knn_dists': [round(x, 4) for x in d.tolist()]}  # per segment, same order as knn_reference_dists
        if probe is not None:  # squared error to the goal, column by column of the probe head
            r['probe_cols'] = (probe.embed(z_end) - probe.embed(goal[:, 0])).pow(2).mean(0).float().tolist()
        return r


def factor_sensitivity(cost, d):
    """cost (n,) of n pairs (state, unrelated goal), d: name -> (n,) error of one simulator factor
    between the two states. Which factor does the cost follow: Spearman with each error, standardised
    coefficients of the rank regression of the cost on all the errors, and the same Spearman among
    the 10 % of pairs with the smallest first error (object already in place: is the rest still seen?)."""
    def z(x):
        r = rankdata(x)
        return (r - r.mean()) / r.std()
    X = np.stack([z(v) for v in d.values()], 1)
    beta = np.linalg.lstsq(X, z(cost), rcond=None)[0]
    first = next(iter(d.values()))
    thr = float(np.quantile(first, 0.1))
    near = first <= thr
    sp = lambda m: {k: float(spearmanr(cost[m], v[m]).statistic) for k, v in d.items()}
    return {'spearman': sp(np.ones(len(cost), bool)), 'rank_beta': dict(zip(d, beta.tolist())),
            'near': {'n': int(near.sum()), 'first_error_max': thr, 'spearman': sp(near)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt-dir', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--val-h5', required=True)
    p.add_argument('--rank-latents', default=None)
    p.add_argument('--head', action='append', required=True, help='name=spec (l2, level2, path)')
    p.add_argument('--goal-steps', type=int, default=15)
    p.add_argument('--start-stride', type=int, default=1)
    p.add_argument('--grad-segments', type=int, default=0,
                   help='if > 0: on that many segments, gradient of the terminal cost w.r.t. the '
                        'actions (norm, cosine with the L2 gradient), at the expert actions and at '
                        'N(0, 1) actions (normalised action space)')
    p.add_argument('--knn-opt-steps', type=int, default=0,
                   help='if > 0 (needs --grad-segments): that many AdamW steps on the actions from the '
                        'N(0, 1) point, per cost, then nearest-neighbour distance of the final predicted '
                        'latent to 10k encoded train latents (is the optimised rollout off the data?)')
    p.add_argument('--knn-probe', default=None,
                   help='with --knn-opt-steps: name of one of the --head entries (a sup head) whose embedding '
                        'columns are read on the final predicted latent of every cost, as a mean squared error '
                        'to the goal per column (does the optimised plan move the object or only the arm?)')
    p.add_argument('--factor-env', default=None,
                   help='pusht or cube: on pairs (segment end, end of another segment), which simulator '
                        'factor error (object position, object angle, agent) each cost follows, on the '
                        'encoded end and on the end predicted by the rollout (labels read for the '
                        'measure only, no head is changed)')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    dev = a.device

    ckpt = Path(a.ckpt_dir) / f'seed{a.seed}' / f'{Path(a.ckpt_dir).name}_object.ckpt'
    hjepa = load_hjepa(ckpt, dev)
    jepa1 = hjepa.jepas[0]
    f, ep_off, ep_len = read_episodes(a.val_h5)
    n_frames = int(ep_off[-1] + ep_len[-1])  # by chunks: the Cube val set is 6 GB of pixels
    z_all = torch.cat([encode_frames(jepa1, f['pixels'][k:min(k + 8192, n_frames)], dev)
                       for k in range(0, n_frames, 8192)]).to(dev)
    mean, std = action_stats(ckpt)
    act_all = (f['action'][:].astype(np.float32) - mean) / std
    act_all = np.nan_to_num(act_all)

    T = a.goal_steps
    starts = segments(ep_off, ep_len, T, a.start_stride)
    frame_idx = starts[:, None] + FRAMESKIP * np.arange(T + 1)[None]          # (n, T+1)
    act_idx = starts[:, None] + np.arange(T * FRAMESKIP)[None]                 # (n, 5T)
    z_seg = z_all[torch.as_tensor(frame_idx, device=dev)]                      # (n, T+1, D)
    acts = torch.as_tensor(act_all[act_idx].reshape(len(starts), T, -1), device=dev)
    z_pred = rollout(jepa1, z_seg[:, 0], acts)                                 # steps 1..T
    goal = z_seg[:, T]
    pred_err = (z_pred - z_seg[:, 1:]).pow(2).sum(-1).mean(0).cpu().tolist()

    rank_z = None
    if a.rank_latents:
        zt = np.load(Path(a.rank_latents) / f'latents_seed{a.seed}.npy', mmap_mode='r')
        idx = np.sort(np.random.default_rng(0).choice(len(zt), min(10000, len(zt)), replace=False))
        rank_z = torch.as_tensor(np.asarray(zt[idx], dtype=np.float32), device=dev)
    else:  # no encoded train set (e.g. a freshly trained world model): val frames
        idx = np.sort(np.random.default_rng(0).choice(len(z_all), min(10000, len(z_all)), replace=False))
        rank_z = z_all[torch.as_tensor(idx, device=dev)]

    results = {'seed': a.seed, 'goal_steps': T, 'n_segments': len(starts),
               'rollout_sq_error_by_step': pred_err, 'heads': {}}
    grad_pts = {}  # init -> (actions, zhat_T with its graph, goal, gradient of the L2 cost)
    if a.grad_segments > 0:
        sub = torch.as_tensor(np.sort(np.random.default_rng(0).choice(
            len(starts), min(a.grad_segments, len(starts)), replace=False)), device=dev)
        noise = torch.randn(acts[sub].shape, generator=torch.Generator().manual_seed(0)).to(acts)
        for init, a0 in (('expert', acts[sub]), ('noise', noise)):
            a0 = a0.clone().requires_grad_(True)
            z_end = rollout.__wrapped__(jepa1, z_seg[sub, 0], a0)[:, -1]  # same rollout, with grad
            g_l2 = torch.autograd.grad((z_end - goal[sub]).pow(2).sum(), a0, retain_graph=True)[0]
            grad_pts[init] = (a0, z_end[:, None], goal[sub][:, None], g_l2.flatten(1).float())
    if grad_pts and a.knn_opt_steps > 0:  # references: encoded val goals, rollouts before any optimisation
        knn = lambda z: float(torch.cdist(z.float(), rank_z.float()).min(1).values.median())
        results['knn_reference'] = {'encoded_goal': knn(goal[sub]), 'expert_rollout': knn(z_pred[sub, -1]),
                                    'noise_rollout': knn(grad_pts['noise'][1][:, 0].detach())}
        # the same distances segment by segment (paired with knn_dists of each head: interval on the ratios)
        results['knn_reference_dists'] = {
            k: [round(x, 4) for x in torch.cdist(z.float(), rank_z.float()).min(1).values.tolist()]
            for k, z in (('encoded_goal', goal[sub]), ('expert_rollout', z_pred[sub, -1]),
                         ('noise_rollout', grad_pts['noise'][1][:, 0].detach()))}
    probe = None
    if grad_pts and a.knn_opt_steps > 0 and a.knn_probe:
        probe = build_head(dict(s.split('=', 1) for s in a.head)[a.knn_probe], hjepa, dev).to(dev).eval()
        with torch.no_grad():
            cols = lambda z: (probe.embed(z) - probe.embed(goal[sub])).pow(2).mean(0).float().tolist()
            results['knn_reference']['probe_cols'] = {
                'start': cols(z_seg[sub, 0]), 'expert_rollout': cols(z_pred[sub, -1]),
                'noise_rollout': cols(grad_pts['noise'][1][:, 0].detach())}
    fac_d = None
    if a.factor_env:  # errors between the state at the end of segment i and at the end of segment perm[i]
        fa = read_factors(f, a.factor_env, 0, n_frames)
        perm = np.random.default_rng(0).permutation(len(starts))
        ob, ag = fa['objet'][frame_idx[:, T]], fa['agent'][frame_idx[:, T]]
        ob2, ag2 = ob[perm], ag[perm]
        fac_d = {'objet_pos': np.linalg.norm(ob[:, :-2] - ob2[:, :-2], axis=1),
                 'objet_angle': np.abs(np.arctan2(ob[:, -1] * ob2[:, -2] - ob[:, -2] * ob2[:, -1],
                                                  ob[:, -2] * ob2[:, -2] + ob[:, -1] * ob2[:, -1])),
                 'agent': np.linalg.norm(ag - ag2, axis=1)}
        goal_perm = goal[torch.as_tensor(perm, device=dev)][:, None]
    rem_enc = np.arange(T, 0, -1)        # z_0 .. z_{T-1}: T .. 1 steps left
    rem_pred = np.arange(T - 1, -1, -1)  # zhat_1 .. zhat_T: T-1 .. 0 steps left
    for spec in a.head:
        name, path = spec.split('=', 1)
        head = build_head(path, hjepa, dev).to(dev).eval()
        with torch.no_grad():
            c_enc = head.pair_cost(z_seg[:, :T], goal[:, None]).float().cpu().numpy()
            c_pred = head.pair_cost(z_pred, goal[:, None]).float().cpu().numpy()
            r = {'encoded': metrics(c_enc, rem_enc), 'predicted': metrics(c_pred, rem_pred)}
            if fac_d is not None:
                r['factor_sensitivity'] = {
                    k: factor_sensitivity(head.pair_cost(z[:, None], goal_perm).float().cpu().numpy()[:, 0], fac_d)
                    for k, z in (('encoded', goal), ('predicted', z_pred[:, -1]))}
            if rank_z is not None:
                e = head.embed(rank_z)
                r['effective_rank'] = None if e is None else effective_rank(e)
                r['embed_dim'] = None if e is None else int(e.shape[-1])
        if grad_pts:
            r['action_grad'] = {k: action_grad(head, *v) for k, v in grad_pts.items()}
            if a.knn_opt_steps > 0:
                r['knn_after_opt'] = knn_after_opt(head, jepa1, z_seg[sub, 0], goal[sub][:, None],
                                                   grad_pts['noise'][0], rank_z, a.knn_opt_steps, probe)
            if hasattr(head, 'scale'):  # SumHead: medians that weight its two terms
                r['sum_scale'] = head.scale.tolist()
        results['heads'][name] = r
        print(name, json.dumps(r), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
