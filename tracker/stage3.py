"""Stage 3: stage 1 + a second matching round by APPEARANCE for tracks that got no box by IoU.

Each track keeps a memory: one fingerprint (512 numbers, length 1) of how its person looks.
Two versions differ in one rule only, when the memory is updated:
    "B": after every match
    "C": only when the box is clean (it overlaps no other box in the frame)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker.kalman import KalmanBox
from tracker.matching import iou_matrix, match
from tracker.stage1 import Track


class AppearanceTracker:
    def __init__(self, iou_threshold=0.3, max_age=90, min_cosine=0.7, memory="C", clean_iou=0.1, keep=0.9):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_cosine = min_cosine    # round 2 accepts a pair only if cosine >= this (tau)
        self.memory = memory            # "B" or "C"
        self.clean_iou = clean_iou      # C: a box is clean if its IoU with every other box is below this
        self.keep = keep                # memory = keep * old + (1 - keep) * new
        self.tracks = []
        self.next_id = 1

    def update(self, frame, det_boxes, det_feats):
        """det_boxes: (N, 4) tlwh boxes, det_feats: (N, 512) their fingerprints.

        Returns [(track_id, box), ...] for every track that has a box in this frame.
        """
        predicted = [t.kf.predict() for t in self.tracks]
        clean = self._clean(det_boxes)
        output = []

        # 1. ROUND 1 (same as stage 1): predicted boxes vs detector boxes by IoU
        matches, left_tracks, left_dets = match(predicted, det_boxes, self.iou_threshold)
        for t_idx, d_idx in matches:
            track = self.tracks[t_idx]
            track.kf.update(det_boxes[d_idx])
            self._after_match(track, det_feats[d_idx], clean[d_idx], frame)
            output.append((track.id, det_boxes[d_idx]))

        # 2. NEW in stage 3. ROUND 2: tracks without a box vs boxes without a track, by appearance
        if left_tracks and left_dets:
            memories = np.array([self.tracks[t].memory for t in left_tracks])
            cosine = det_feats[left_dets] @ memories.T          # (boxes, tracks); length 1 -> dot = cosine
            rows, cols = linear_sum_assignment(cosine, maximize=True)
            used = set()
            for r, c in zip(rows, cols):
                if cosine[r, c] >= self.min_cosine:
                    track, d_idx = self.tracks[left_tracks[c]], left_dets[r]
                    track.kf = KalmanBox(det_boxes[d_idx])        # found again, maybe far away: start the motion fresh
                    self._after_match(track, det_feats[d_idx], clean[d_idx], frame)
                    output.append((track.id, det_boxes[d_idx]))
                    used.add(d_idx)
            left_dets = [d for d in left_dets if d not in used]

        # 3. boxes still without a track: new person, new ID, memory = its first fingerprint
        for d_idx in left_dets:
            track = Track(self.next_id, det_boxes[d_idx], frame)
            track.memory = det_feats[d_idx].copy()
            self.next_id += 1
            self.tracks.append(track)
            output.append((track.id, det_boxes[d_idx]))

        # 4. a track with no box waits up to max_age, then is deleted (same as stage 1)
        self.tracks = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        return output

    def _clean(self, det_boxes):
        """True for each box whose IoU with every OTHER box of the frame is below clean_iou."""
        if len(det_boxes) < 2:
            return np.ones(len(det_boxes), dtype=bool)
        ious = iou_matrix(det_boxes, det_boxes)
        np.fill_diagonal(ious, 0)                                # a box always overlaps itself
        return ious.max(axis=1) < self.clean_iou

    def _after_match(self, track, feat, is_clean, frame):
        track.last_frame = frame
        if self.memory == "B" or is_clean:                       # the ONE rule where B and C differ
            mixed = self.keep * track.memory + (1 - self.keep) * feat
            track.memory = mixed / np.linalg.norm(mixed)
