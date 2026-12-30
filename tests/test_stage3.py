import numpy as np

from tracker.stage1 import SortTracker
from tracker.stage3 import AppearanceTracker

RED = np.eye(1, 512, 0)[0]     # fingerprint of "red jacket"
BLUE = np.eye(1, 512, 1)[0]    # fingerprint of "blue coat" (cosine with RED = 0)


def ids(output):
    return sorted(track_id for track_id, _ in output)


def test_without_round_two_it_is_stage_1():
    # min_cosine above 1 can never be reached, so round 2 never matches: same IDs as stage 1
    a, b = AppearanceTracker(max_age=5, min_cosine=1.01), SortTracker(max_age=5)
    frames = [np.array([[0, 0, 10, 10], [50, 0, 10, 10]]), np.array([[2, 0, 10, 10]]),
              np.zeros((0, 4)), np.array([[90, 0, 10, 10], [6, 0, 10, 10]])]
    for f, boxes in enumerate(frames, start=1):
        feats = np.tile(RED, (len(boxes), 1))
        assert ids(a.update(f, boxes, feats)) == ids(b.update(f, boxes))


def test_person_found_again_far_away_by_appearance():
    # Sara (red) is hidden for 2 frames and comes back far from where the Kalman filter expects her
    t = AppearanceTracker(max_age=90, min_cosine=0.7)
    t.update(1, np.array([[0, 0, 10, 10]]), np.array([RED]))
    t.update(2, np.zeros((0, 4)), np.zeros((0, 512)))
    t.update(3, np.zeros((0, 4)), np.zeros((0, 512)))
    out = t.update(4, np.array([[200, 0, 10, 10]]), np.array([RED]))   # IoU 0: round 1 fails
    assert ids(out) == [1]                                              # round 2: same look -> ID 1 again


def test_different_look_far_away_gets_new_id():
    t = AppearanceTracker(max_age=90, min_cosine=0.7)
    t.update(1, np.array([[0, 0, 10, 10]]), np.array([RED]))
    out = t.update(2, np.array([[200, 0, 10, 10]]), np.array([BLUE]))  # cosine 0 < 0.7
    assert ids(out) == [2]


def test_round_one_does_not_look_at_appearance():
    # a box right where the track is predicted is matched by IoU, even with another look
    t = AppearanceTracker(max_age=90, min_cosine=0.7)
    t.update(1, np.array([[0, 0, 10, 10]]), np.array([RED]))
    assert ids(t.update(2, np.array([[0, 0, 10, 10]]), np.array([BLUE]))) == [1]


def test_memory_b_always_updates_c_only_clean_boxes():
    # frame 2: the two boxes overlap (IoU 0.43 > 0.1), and track 1's box looks blue
    boxes1 = np.array([[0, 0, 10, 10], [100, 0, 10, 10]])
    boxes2 = np.array([[0, 0, 10, 10], [4, 0, 10, 10]])
    memories = {}
    for version in ("B", "C"):
        t = AppearanceTracker(max_age=90, memory=version)
        t.update(1, boxes1, np.array([RED, RED]))
        t.update(2, boxes2, np.array([BLUE, RED]))
        memories[version] = t.tracks[0].memory
    assert memories["C"][0] == 1.0 and memories["C"][1] == 0.0      # C kept the old "red" memory
    assert memories["B"][1] > 0                                      # B mixed in some "blue"
    assert np.isclose(np.linalg.norm(memories["B"]), 1.0)           # memory keeps length 1
