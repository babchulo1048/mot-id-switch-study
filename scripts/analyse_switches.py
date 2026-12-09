"""Find every ID switch of one tracker run and count the likely causes per video.

Example (from the repo folder):
    python -m scripts.analyse_switches stage1_val_tuned MOT17-10-FRCNN MOT17-11-FRCNN --gt outputs/half/val
It reads outputs/<tracker>/<sequence>.txt and <gt>/<sequence>/gt/gt.txt, prints a table,
saves it in outputs/<tracker>/switch_causes.txt and writes every switch to outputs/<tracker>/switches.csv.
"""
import argparse
import csv
from pathlib import Path

from tracker.io_mot import read_sequence_length
from tracker.switches import find_switches, load_gt, load_tracks

CAUSES = ["lost", "swap", "break"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracker", help="folder name inside outputs/, for example stage1_val_tuned")
    parser.add_argument("sequences", nargs="+")
    parser.add_argument("--gt", default="outputs/half/val")
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()

    all_rows, lines = [], []
    lines.append(f"{'video':<16}{'switches':>9}" + "".join(f"{c:>8}" for c in CAUSES))
    totals = dict.fromkeys(CAUSES, 0)
    for seq in args.sequences:
        gt_dir = Path(args.gt) / seq
        n_frames = read_sequence_length(gt_dir / "seqinfo.ini")
        switches = find_switches(load_gt(gt_dir / "gt" / "gt.txt"),
                                 load_tracks(Path(args.outputs) / args.tracker / f"{seq}.txt"), n_frames)
        counts = {c: sum(s["cause"] == c for s in switches) for c in CAUSES}
        for c in CAUSES:
            totals[c] += counts[c]
        lines.append(f"{seq:<16}{len(switches):>9}" + "".join(f"{counts[c]:>8}" for c in CAUSES))
        all_rows += [{"video": seq, **s} for s in switches]
    lines.append(f"{'ALL':<16}{len(all_rows):>9}" + "".join(f"{totals[c]:>8}" for c in CAUSES))
    print("\n".join(lines))
    (Path(args.outputs) / args.tracker / "switch_causes.txt").write_text("\n".join(lines) + "\n")

    out = Path(args.outputs) / args.tracker / "switches.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "frame", "person", "old_id", "new_id",
                                               "gap", "cause", "visibility", "crowd"])
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
