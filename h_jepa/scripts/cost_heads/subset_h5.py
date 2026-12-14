"""Copy episodes [first, last) of an HDF5 episode set into a new file (same columns).

  python subset_h5.py pusht_expert_train.h5 pusht_expert_dev.h5 2000 2200
"""
import sys

import h5py
import hdf5plugin
import numpy as np

src, dst = h5py.File(sys.argv[1], 'r'), h5py.File(sys.argv[2] + '.tmp', 'w')
e0, e1 = int(sys.argv[3]), int(sys.argv[4])
ep_len, ep_off = src['ep_len'][:], src['ep_offset'][:]
print(len(ep_len), 'episodes,', int(ep_len.sum()), 'frames in the source')
a, b = int(ep_off[e0]), int(ep_off[e1 - 1] + ep_len[e1 - 1])
n_frames, n_ep = int(ep_len.sum()), len(ep_len)
for k, d in src.items():
    if k == 'ep_offset':
        dst[k] = ep_off[e0:e1] - a
    elif d.shape and d.shape[0] == n_frames:
        x = d[a:b]
        if k in ('ep_idx', 'episode_idx'):
            x = x - x[0]
        dst.create_dataset(k, data=x, chunks=True, **(hdf5plugin.Zstd() if x.ndim > 2 else {}))
    elif d.shape and d.shape[0] == n_ep:
        dst[k] = d[e0:e1]
    else:
        src.copy(k, dst)
for k, v in src.attrs.items():
    dst.attrs[k] = v
print({k: dst[k].shape for k in dst})
dst.close()
import os
os.replace(sys.argv[2] + '.tmp', sys.argv[2])
