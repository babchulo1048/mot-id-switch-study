import numpy as np

from tracker.fingerprints import half_range, load_fingerprints


def make_file(tmp_path):
    # 4 boxes, NOT sorted by frame (like the real det.txt files)
    rows = np.array([
        [3, -1, 10, 10, 5, 5, 1.0],
        [1, -1, 20, 20, 5, 5, 0.9],
        [3, -1, 30, 30, 5, 5, 0.8],
        [2, -1, 40, 40, 5, 5, 0.7],
    ])
    feats = np.eye(4, 512)                # fingerprint k = 1 at position k
    path = tmp_path / "f.npz"
    np.savez(path, **{"V_rows": rows, "V_feats": feats.astype(np.float16)})
    return path


def test_keeps_file_order_inside_a_frame(tmp_path):
    out = load_fingerprints(make_file(tmp_path), "V", 1, 3)
    assert sorted(out) == [1, 2, 3]
    assert out[3].shape == (2, 512)
    assert out[3][0, 0] == 1 and out[3][1, 2] == 1     # rows 0 and 2 of the file, in that order


def test_second_part_is_renumbered_from_1(tmp_path):
    out = load_fingerprints(make_file(tmp_path), "V", 2, 3)   # frames 2..3 become 1..2
    assert sorted(out) == [1, 2]
    assert out[1][0, 3] == 1                            # old frame 2 = file row 3
    assert out[2].shape == (2, 512)


def test_half_range_matches_the_half_split():
    assert half_range(525, "train") == (1, 262)
    assert half_range(525, "val") == (263, 525)
    assert half_range(525, "full") == (1, 525)
