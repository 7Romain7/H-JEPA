"""Linear probe: can the object state and the agent state be read from the level-1 latents,
encoded and predicted in rollout?

A ridge regression is fitted on encoded train latents (latents written by encode_latents.py
with --env, which stores the simulator factors) and scored by R2 on held-out trajectories,
on the encoded latents and on the latents predicted k model steps ahead with the expert
actions (history 1, as in planning). If the object cannot be decoded from the predicted
latents, no planning cost can recover it.

  python cost_probe.py --ckpt-dir $HJEPA_HOME/ckpts/cube/cube_lewm --seed 42 --env cube \
      --latents $HJEPA_HOME/latents/cube_lewm_train --val-h5 $HJEPA_HOME/cube_single_expert_val.h5 \
      --out $HJEPA_HOME/cube_lewm/results/probe/seed42.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cost_diagnostic import rollout, segments
from cost_heads_data import (FRAMESKIP, Latents, action_stats, encode_frames, load_hjepa,
                             read_episodes, read_factors)


def r2(pred, target):
    res = (pred - target).pow(2).sum(0)
    tot = (target - target.mean(0)).pow(2).sum(0)
    return (1 - res / tot).cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt-dir', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--env', choices=['pusht', 'cube'], required=True)
    p.add_argument('--latents', required=True)
    p.add_argument('--val-h5', required=True)
    p.add_argument('--depths', type=int, nargs='+', default=[1, 2, 4, 8, 15])
    p.add_argument('--fit-frames', type=int, default=200000)
    p.add_argument('--ridge', type=float, default=1e-3)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    dev = a.device

    lat = Latents(a.latents, a.seed)
    assert lat.factors, 'no simulator factors: encode the train set with encode_latents.py --env'
    idx = np.sort(np.random.default_rng(0).choice(len(lat.z), min(a.fit_frames, len(lat.z)), replace=False))
    z = lat.z[idx].to(dev).double()
    mean, std = z.mean(0), z.std(0) + 1e-6

    def design(x):
        x = (x.double() - mean) / std
        return torch.cat([x, torch.ones(len(x), 1, device=dev, dtype=torch.double)], 1)

    X = design(z)
    A = X.T @ X + a.ridge * len(X) * torch.eye(X.shape[1], device=dev, dtype=torch.double)
    W, tstat = {}, {}
    for k, v in lat.factors.items():
        t = torch.as_tensor(v[idx], device=dev).double()
        tstat[k] = (t.mean(0), t.std(0) + 1e-6)
        W[k] = torch.linalg.solve(A, X.T @ ((t - tstat[k][0]) / tstat[k][1]))

    def predict(x, k):
        return design(x) @ W[k] * tstat[k][1] + tstat[k][0]

    ckpt = Path(a.ckpt_dir) / f'seed{a.seed}' / f'{Path(a.ckpt_dir).name}_object.ckpt'
    jepa1 = load_hjepa(ckpt, dev).jepas[0]
    f, ep_off, ep_len = read_episodes(a.val_h5)
    n_frames = int(ep_off[-1] + ep_len[-1])
    z_all = torch.cat([encode_frames(jepa1, f['pixels'][k:min(k + 8192, n_frames)], dev)
                       for k in range(0, n_frames, 8192)]).to(dev)
    fac = {k: torch.as_tensor(v, device=dev).double()
           for k, v in read_factors(f, a.env, 0, n_frames).items()}
    amean, astd = action_stats(ckpt)
    act_all = np.nan_to_num((f['action'][:n_frames].astype(np.float32) - amean) / astd)

    res = {'seed': a.seed, 'env': a.env, 'fit_frames': int(len(idx)),
           'columns': {'objet': 'position, cos, sin of the angle', 'agent': 'position (and gripper on cube)'},
           'encoded': {k: r2(predict(z_all, k), fac[k]) for k in fac}, 'predicted': {}}
    for T in a.depths:
        starts = segments(ep_off, ep_len, T, 1)
        if len(starts) == 0:
            continue
        act_idx = starts[:, None] + np.arange(T * FRAMESKIP)[None]
        acts = torch.as_tensor(act_all[act_idx].reshape(len(starts), T, -1), device=dev)
        st = torch.as_tensor(starts, device=dev)
        z_pred = torch.cat([rollout(jepa1, z_all[st[i:i + 4096]], acts[i:i + 4096])[:, -1]
                            for i in range(0, len(starts), 4096)])
        end = st + FRAMESKIP * T
        res['predicted'][str(T)] = {k: r2(predict(z_pred, k), fac[k][end]) for k in fac}
    for kind in ('encoded',):
        print(kind, {k: [round(x, 3) for x in v] for k, v in res[kind].items()}, flush=True)
    for T, v in res['predicted'].items():
        print('predicted', T, {k: [round(x, 3) for x in r] for k, r in v.items()}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
