"""Find every ID switch in a tracker output and label its likely cause.

The matching follows the same rules as the CLEAR metric in TrackEval (the IDSW
column), so the number of switches per video is the same as TrackEval's.
No images are needed: only gt.txt and the tracker output file.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker.matching import iou_matrix

PEDESTRIAN = 1
DISTRACTOR_CLASSES = {2, 7, 8, 12}   # person on vehicle, static person, distractor, reflection
MATCH_IOU = 0.5                      # TrackEval: a tracker box covers a true box if IoU >= 0.5
EMPTY_GT = (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0, int), np.zeros(0, int), np.zeros(0))
EMPTY_TRACKS = (np.zeros(0, int), np.zeros((0, 4)))


def load_gt(path):
    """gt.txt -> {frame: (ids, boxes, classes, flags, visibility)}."""
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    frames = {}
    for f in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == f]
        frames[f] = (rows[:, 1].astype(int), rows[:, 2:6], rows[:, 7].astype(int),
                     rows[:, 6].astype(int), rows[:, 8])
    return frames


def load_tracks(path):
    """Tracker output -> {frame: (ids, boxes)}."""
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    frames = {}
    for f in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == f]
        frames[f] = (rows[:, 1].astype(int), rows[:, 2:6])
    return frames


def _hungarian(scores):
    """Best one-to-one pairs; pairs with score 0 are not matches."""
    rows, cols = linear_sum_assignment(-scores)
    return [(r, c) for r, c in zip(rows, cols) if scores[r, c] > 0]


def find_switches(gt, tracks, n_frames):
    """Walk through the video frame by frame and record every ID switch.

    Returns a list of dicts, one per switch:
      frame, person (true id), old_id, new_id, gap (frames since the person was
      last covered), cause, visibility, crowd (largest IoU with another person).
    """
    last_id = {}         # person -> tracker id that covered them last time (any frame)
    last_frame = {}      # person -> frame of that last cover
    previous_pair = {}   # person -> tracker id in the previous frame only
    owner = {}           # tracker id -> person it covered last time
    switches = []

    for f in range(1, n_frames + 1):
        g_ids, g_boxes, g_cls, g_flag, g_vis = gt.get(f, EMPTY_GT)
        t_ids, t_boxes = tracks.get(f, EMPTY_TRACKS)

        # 1. Tracker boxes on a distractor (e.g. a person in a car) are removed, not counted.
        if len(g_ids) and len(t_ids):
            ious = iou_matrix(g_boxes, t_boxes)
            ious[ious < MATCH_IOU] = 0
            removed = [c for r, c in _hungarian(ious) if g_cls[r] in DISTRACTOR_CLASSES]
            keep = np.setdiff1d(np.arange(len(t_ids)), removed)
            t_ids, t_boxes = t_ids[keep], t_boxes[keep]

        # 2. Only pedestrians that are marked "to evaluate" count.
        keep = (g_cls == PEDESTRIAN) & (g_flag != 0)
        g_ids, g_boxes, g_vis = g_ids[keep], g_boxes[keep], g_vis[keep]
        if len(g_ids) == 0:
            continue                    # nobody to cover: keep last frame's pairs (as TrackEval does)
        if len(t_ids) == 0:
            previous_pair = {}
            continue

        # 3. Match: keeping last frame's pair counts most (+1000), then the larger IoU.
        ious = iou_matrix(g_boxes, t_boxes)
        same_as_before = np.array([[previous_pair.get(g) == t for t in t_ids] for g in g_ids])
        scores = 1000 * same_as_before + ious
        scores[ious < MATCH_IOU] = 0
        crowd = iou_matrix(g_boxes, g_boxes) - np.eye(len(g_ids))

        pairs = _hungarian(scores)
        for r, c in pairs:
            person, new_id = g_ids[r], t_ids[c]
            old_id = last_id.get(person)
            if old_id is not None and old_id != new_id:
                gap = f - last_frame[person]
                switches.append({
                    "frame": f, "person": int(person), "old_id": int(old_id), "new_id": int(new_id),
                    "gap": int(gap), "cause": _cause(gap, owner.get(new_id), person),
                    "visibility": float(g_vis[r]), "crowd": float(crowd[r].max(initial=0)),
                })
        # 4. Remember who covered whom, for the next frames.
        for r, c in pairs:
            last_id[g_ids[r]] = t_ids[c]
            last_frame[g_ids[r]] = f
            owner[t_ids[c]] = g_ids[r]
        previous_pair = {g_ids[r]: t_ids[c] for r, c in pairs}

    return switches


def _cause(gap, new_id_owner, person):
    """Label one switch. Three cases, checked in this order:

    lost  - the person was not covered for at least one frame before the switch
            (missed by the detector or hidden) and came back with another ID.
    swap  - covered without a break, and the new ID was following ANOTHER person
            before: two people close together exchanged IDs.
    break - covered without a break, and the new ID never followed anyone else:
            the track broke and a fresh ID took over.
    """
    if gap > 1:
        return "lost"
    if new_id_owner is not None and new_id_owner != person:
        return "swap"
    return "break"
