import numpy as np

from tracker.switches import find_switches

PERSON = 1   # pedestrian class in gt.txt


def make_gt(rows):
    """rows: (frame, person, left, top, width, height) -> the dict that load_gt returns."""
    frames = {}
    for f in sorted({r[0] for r in rows}):
        part = [r for r in rows if r[0] == f]
        frames[f] = (np.array([r[1] for r in part]), np.array([r[2:6] for r in part], float),
                     np.full(len(part), PERSON), np.ones(len(part), int), np.ones(len(part)))
    return frames


def make_tracks(rows):
    """rows: (frame, track_id, left, top, width, height) -> the dict that load_tracks returns."""
    frames = {}
    for f in sorted({r[0] for r in rows}):
        part = [r for r in rows if r[0] == f]
        frames[f] = (np.array([r[1] for r in part]), np.array([r[2:6] for r in part], float))
    return frames


def test_same_id_all_the_time_is_no_switch():
    gt = make_gt([(f, 1, 10 * f, 0, 20, 50) for f in range(1, 6)])
    tracks = make_tracks([(f, 7, 10 * f, 0, 20, 50) for f in range(1, 6)])
    assert find_switches(gt, tracks, 5) == []


def test_person_lost_for_two_frames_comes_back_with_new_id():
    gt = make_gt([(f, 1, 0, 0, 20, 50) for f in range(1, 7)])
    # ID 7 covers frames 1-2, nothing covers frames 3-4, ID 9 covers frames 5-6
    tracks = make_tracks([(1, 7, 0, 0, 20, 50), (2, 7, 0, 0, 20, 50),
                          (5, 9, 0, 0, 20, 50), (6, 9, 0, 0, 20, 50)])
    [s] = find_switches(gt, tracks, 6)
    assert (s["frame"], s["old_id"], s["new_id"], s["gap"], s["cause"]) == (5, 7, 9, 3, "lost")


def test_two_people_exchange_ids_is_two_swaps():
    # person 1 on the left, person 2 on the right; at frame 3 the two track IDs change sides
    rows_gt, rows_tr = [], []
    for f in range(1, 5):
        rows_gt += [(f, 1, 0, 0, 20, 50), (f, 2, 100, 0, 20, 50)]
        left, right = (7, 8) if f < 3 else (8, 7)
        rows_tr += [(f, left, 0, 0, 20, 50), (f, right, 100, 0, 20, 50)]
    switches = find_switches(make_gt(rows_gt), make_tracks(rows_tr), 4)
    assert len(switches) == 2
    assert all(s["cause"] == "swap" and s["frame"] == 3 and s["gap"] == 1 for s in switches)


def test_fresh_id_without_a_break_is_a_break():
    gt = make_gt([(f, 1, 0, 0, 20, 50) for f in range(1, 5)])
    tracks = make_tracks([(1, 7, 0, 0, 20, 50), (2, 7, 0, 0, 20, 50),
                          (3, 9, 0, 0, 20, 50), (4, 9, 0, 0, 20, 50)])
    [s] = find_switches(gt, tracks, 4)
    assert (s["frame"], s["gap"], s["cause"]) == (3, 1, "break")


def test_box_with_low_overlap_does_not_cover_the_person():
    # IoU of [0,0,20,50] and [10,0,20,50] is 1/3, below 0.5: the person is not covered,
    # so the change from ID 7 to ID 9 is not counted
    gt = make_gt([(f, 1, 0, 0, 20, 50) for f in range(1, 4)])
    tracks = make_tracks([(1, 7, 0, 0, 20, 50), (2, 9, 10, 0, 20, 50), (3, 7, 0, 0, 20, 50)])
    assert find_switches(gt, tracks, 3) == []
