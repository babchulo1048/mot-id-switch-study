"""Count how long people were not covered before a "lost" ID switch.

Example (from the repo folder, after scripts.analyse_switches):
    python -m scripts.lost_gaps stage1_val_tuned --max-age 90
It reads outputs/<tracker>/switches.csv, prints a table and saves it in
outputs/<tracker>/lost_gaps.txt.
"""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracker", help="folder name inside outputs/, for example stage1_val_tuned")
    parser.add_argument("--max-age", type=int, default=90, help="the max_age the tracker was run with")
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()

    folder = Path(args.outputs) / args.tracker
    with open(folder / "switches.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["cause"] == "lost"]

    # gap = frames since the person was last covered, so gap - 1 frames had no cover
    missing = [int(r["gap"]) - 1 for r in rows]
    groups = [
        (f"1-9 frames", sum(1 <= m <= 9 for m in missing)),
        (f"10-{args.max_age} frames", sum(10 <= m <= args.max_age for m in missing)),
        (f"more than {args.max_age} frames", sum(m > args.max_age for m in missing)),
    ]
    lines = [f"lost switches of {args.tracker} (max_age {args.max_age}), by frames without cover",
             f"{'not covered for':<24}{'switches':>9}"]
    lines += [f"{name:<24}{count:>9}" for name, count in groups]
    lines.append(f"{'ALL':<24}{len(missing):>9}")
    print("\n".join(lines))
    (folder / "lost_gaps.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
