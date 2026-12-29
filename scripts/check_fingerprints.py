"""Check that the fingerprint file lines up with our half-split detection files.

Example (from the repo folder, after downloading the file from Kaggle):
    python -m scripts.check_fingerprints data/fingerprints/frcnn_det_fingerprints.npz
For every video and half, each frame must have one fingerprint per box, and the boxes must be the same.
"""
import argparse
from pathlib import Path

import numpy as np

from tracker.fingerprints import half_range, load_fingerprints
from tracker.io_mot import load_detections, read_sequence_length

FRCNN = [f"MOT17-{n:02d}-FRCNN" for n in (2, 4, 5, 9, 10, 11, 13)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz")
    parser.add_argument("--data", default="data/MOT17/train")
    parser.add_argument("--half", default="outputs/half")
    args = parser.parse_args()

    data = np.load(args.npz)
    all_ok = True
    for seq in FRCNN:
        n_frames = read_sequence_length(Path(args.data) / seq / "seqinfo.ini")
        for part in ("train", "val"):
            first, last = half_range(n_frames, part)
            feats = load_fingerprints(args.npz, seq, first, last)
            dets = load_detections(Path(args.half) / part / seq / "det" / "det.txt")
            rows = data[f"{seq}_rows"]
            rows = rows[(rows[:, 0] >= first) & (rows[:, 0] <= last)]
            same_count = sorted(feats) == sorted(dets) and all(len(feats[f]) == len(dets[f]) for f in dets)
            # boxes in the same order: compare the npz rows with the half file, frame by frame
            same_boxes = same_count and all(
                np.allclose(rows[rows[:, 0] == f + first - 1][:, 2:6], dets[f][:, :4], atol=0.01) for f in dets)
            norms = np.concatenate([np.linalg.norm(feats[f], axis=1) for f in feats])
            ok = same_count and same_boxes and np.allclose(norms, 1, atol=0.01)
            all_ok &= ok
            n_boxes = sum(len(v) for v in dets.values())
            print(f"{seq} {part:5}: {n_boxes:6d} boxes  {'OK' if ok else 'MISMATCH'}")
    print("ALL OK" if all_ok else "SOMETHING DOES NOT MATCH")


if __name__ == "__main__":
    main()
