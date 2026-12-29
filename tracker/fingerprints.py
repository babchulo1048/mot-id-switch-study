"""Read appearance fingerprints of detector boxes (computed on Kaggle, kept in data/, never in git).

The .npz file holds, for each video, two arrays:
    <video>_rows   the det.txt rows of the whole video, in file order (frame, -1, left, top, width, height, score)
    <video>_feats  one fingerprint (512 numbers, length 1) per row
"""
import numpy as np


def load_fingerprints(npz_path, sequence, first, last):
    """Fingerprints of the boxes in frames first..last, with frames renumbered from 1.

    Returns {frame: array (N, 512)}. Inside a frame the rows keep the det.txt order,
    the same order load_detections() uses, so row k of a frame belongs to box k.
    """
    data = np.load(npz_path)
    rows = data[f"{sequence}_rows"]
    feats = data[f"{sequence}_feats"].astype(np.float32)
    keep = (rows[:, 0] >= first) & (rows[:, 0] <= last)
    by_frame = {}
    for row, feat in zip(rows[keep], feats[keep]):
        by_frame.setdefault(int(row[0]) - first + 1, []).append(feat)
    return {frame: np.array(f) for frame, f in by_frame.items()}


def half_range(n_frames, part):
    """First and last frame of a part: 'train' = first half, 'val' = second half, 'full' = all."""
    half = n_frames // 2                  # same cut as scripts/make_half_split.py
    return {"train": (1, half), "val": (half + 1, n_frames), "full": (1, n_frames)}[part]
