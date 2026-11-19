"""Stage 2: TeleRAG's IVF4096 FlatIP centroids and cluster sizes (replaces training our own index)."""
import numpy as np
import torch

from common import DIM, GB, IDX, WORK, is_done, mark_done, save_npy, status

STAGE = 'index'
if is_done(STAGE):
    raise SystemExit(0)

cen = torch.load(IDX / 'IVF4096,FlatIP.centroids.pt', weights_only=True).float().numpy()
meta = torch.load(IDX / 'IVF4096,FlatIP.cluster_meta.pt', weights_only=True)
meta = np.array([(int(s), int(e)) for s, e in meta], dtype=np.int64)
assert cen.shape == (4096, DIM), cen.shape
assert meta.shape == (4096, 2) and meta[0, 0] == 0 and (meta[1:, 0] == meta[:-1, 1]).all(), 'meta not contiguous'

counts = meta[:, 1] - meta[:, 0]
nbytes = counts * DIM * 4
save_npy(WORK / STAGE / 'centroids.npy', cen.astype(np.float32))
save_npy(WORK / STAGE / 'cluster_meta.npy', meta)
save_npy(WORK / STAGE / 'cluster_sizes.npy', counts)
save_npy(WORK / STAGE / 'cluster_bytes.npy', nbytes)
msg = (f'{counts.sum():,} vectors, {nbytes.sum():,} bytes ({nbytes.sum() / GB:.2f} GiB, {nbytes.sum() / 1e9:.2f} GB); '
       f'cluster MB min/median/max {nbytes.min() / 2**20:.2f}/{np.median(nbytes) / 2**20:.2f}/{nbytes.max() / 2**20:.2f}')
mark_done(STAGE, msg)
status(f'Stage 2 index done: {msg}')
