"""Shared I/O for the cost-head experiments: checkpoints, frames, actions, level-1 latents."""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (pixels are stored with an HDF5 compression plugin)
import numpy as np
import torch
import torch.nn.functional as F

from data import IMAGENET_STATS, NORMALIZER_ARTIFACT_FILENAME, load_normalizer_artifact

FRAMESKIP = 5  # level-1 frameskip of Push-T and Cube: one model step = 5 env steps

# queries of the configurable cost (QueryHead): object, agent or arm, everything
QUERY_NAMES = {'pusht': ['bloc', 'agent', 'tout'], 'cube': ['cube', 'bras', 'tout']}


def read_factors(f, env, start, stop):
    """Simulator-state factors of rows start:stop, unnormalized: 'objet' (position, then
    cos and sin of the angle) and 'agent' (agent position, or effector position and gripper)."""
    def col(name):
        return f[name][start:stop].astype(np.float32)

    if env == 'pusht':
        st = col('state')  # agent xy, block xy, block angle, agent velocity
        objet = np.concatenate([st[:, 2:4], np.cos(st[:, 4:5]), np.sin(st[:, 4:5])], 1)
        agent = st[:, 0:2]
    elif env == 'cube':
        yaw = col('privileged_block_0_yaw')
        objet = np.concatenate([col('privileged_block_0_pos'), np.cos(yaw), np.sin(yaw)], 1)
        agent = np.concatenate([col('proprio_effector_pos'), col('proprio_gripper_opening')], 1)
    elif env == 'ant':  # a single factor: the xy position of the ant in the maze
        return {'xy': col('xy')}
    else:
        raise ValueError(env)
    return {'objet': objet, 'agent': agent}


def read_proprio(f, ckpt_path, start, stop):
    """Normalized proprio of rows start:stop for a model with a proprio stream (AntMaze):
    qpos[2:] then qvel, as keys_to_merge of ant_flat, with the stats saved next to the checkpoint."""
    art = load_normalizer_artifact(Path(ckpt_path).parent / NORMALIZER_ARTIFACT_FILENAME)
    st = art['stats']['proprio']
    mean, std = (np.asarray(st[k], np.float32).reshape(-1) for k in ('mean', 'std'))
    x = np.concatenate([f['qpos'][start:stop, 2:], f['qvel'][start:stop]], 1).astype(np.float32)
    return (x - mean) / std


def load_hjepa(ckpt_path, device='cuda'):
    hjepa = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    hjepa = hjepa.to(device).eval()
    for p in hjepa.parameters():
        p.requires_grad_(False)
    return hjepa


def action_stats(ckpt_path):
    art = load_normalizer_artifact(Path(ckpt_path).parent / NORMALIZER_ARTIFACT_FILENAME)
    st = art['stats']['action']
    return (np.asarray(st['mean'], np.float32).reshape(-1),
            np.asarray(st['std'], np.float32).reshape(-1))


_MEAN = torch.tensor(IMAGENET_STATS['mean']).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STATS['std']).view(1, 3, 1, 1)
_STATS_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def preprocess(pixels_uint8, device, img_size=224):
    """(N, H, W, 3) uint8 -> (N, 3, img_size, img_size) float, ImageNet-normalized (as planning_eval)."""
    dev = torch.device(device)
    if dev not in _STATS_CACHE:
        _STATS_CACHE[dev] = (_MEAN.to(dev), _STD.to(dev))
    mean, std = _STATS_CACHE[dev]
    x = torch.as_tensor(pixels_uint8).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    x = (x - mean) / std
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode='bilinear', antialias=True)
    return x


@torch.inference_mode()
def encode_frames(jepa1, pixels_uint8, device, batch=512, proprio=None, img_size=224):
    """Level-1 embeddings of individual frames: (N, D) float32 on CPU.
    proprio: (N, P) normalized proprio, for models with a proprio stream."""
    out = []
    for i in range(0, len(pixels_uint8), batch):
        x = preprocess(pixels_uint8[i:i + batch], device, img_size)
        info = {'pixels': x.unsqueeze(1)}
        if proprio is not None:
            info['proprio'] = torch.as_tensor(proprio[i:i + batch]).to(device).unsqueeze(1)
        info = jepa1.encode(info)
        out.append(info['embed_0'][:, 0].float().cpu())
    return torch.cat(out)


def read_episodes(h5_path, max_episodes=None):
    f = h5py.File(h5_path, 'r')
    ep_len = f['ep_len'][:].astype(np.int64)
    ep_off = f['ep_offset'][:].astype(np.int64)
    if max_episodes is not None:
        ep_len, ep_off = ep_len[:max_episodes], ep_off[:max_episodes]
    return f, ep_off, ep_len


def stacked_actions(actions_norm, ep_off, ep_len, i, n_steps):
    """Level-1 actions for model steps starting at raw index i (inside one episode):
    step k concatenates raw actions i+5k .. i+5k+4, as the dataset/planner stack them."""
    idx = i + np.arange(n_steps * FRAMESKIP)
    return actions_norm[idx].reshape(n_steps, FRAMESKIP * actions_norm.shape[-1])


class Latents:
    """Encoded train set of one model seed: z (N, D) at every raw frame, episode bounds."""

    def __init__(self, directory, seed):
        d = Path(directory)
        self.z = torch.from_numpy(np.load(d / f'latents_seed{seed}.npy').astype(np.float32))
        meta = np.load(d / 'meta.npz')
        self.ep_off, self.ep_len = meta['ep_offset'], meta['ep_len']
        # simulator-state factors, present when the set was encoded with --env
        self.factors = {k[2:]: meta[k] for k in meta.files if k.startswith('f_')}
        ep_end = self.ep_off + self.ep_len
        # episode end (exclusive) of every frame
        self.frame_end = np.repeat(ep_end, self.ep_len)
        self.frame_ep_start = np.repeat(self.ep_off, self.ep_len)

    def to(self, device):
        self.z = self.z.to(device)
        self.frame_end_t = torch.as_tensor(self.frame_end, device=device)
        return self

    def sample_starts(self, n, min_future_steps, gen, device):
        """Raw indices i such that i + FRAMESKIP * min_future_steps is in the same episode."""
        need = FRAMESKIP * min_future_steps
        N = self.z.shape[0]
        out = torch.empty(0, dtype=torch.long, device=device)
        while out.numel() < n:
            i = torch.randint(0, N, (2 * n,), generator=gen, device=device)
            ok = i + need < self.frame_end_t[i]
            out = torch.cat([out, i[ok]])
        return out[:n]
