# mot-id-switch-study

A multi-object people tracker written from scratch (no tracking library), and a step-by-step study of
**identity switches** on MOT17. Each stage adds one idea, and each idea is measured with the same fair
evaluation, so the table shows what every change really does — including the change that did not help.

**Report (2 pages):** [report/report.pdf](report/report.pdf)

## Results

Second halves of the 7 MOT17 training videos, public **FRCNN** detections, scored with
[TrackEval](https://github.com/JonathonLuiten/TrackEval). `max_age` was tuned on the **first** halves
(stages 0 and 1; rows 1b and 2 reuse the stage 1 value). All other settings were fixed by hand in advance.
Every score comes from a file in [`results/`](results/).

| Stage | What changes | max_age | ID switches ↓ | IDF1 ↑ | HOTA ↑ | MOTA ↑ |
|---|---|---|---|---|---|---|
| 0 | IoU with each track's last box + Hungarian matching | 90 | 808 | 55.0 | 49.5 | 46.7 |
| 1 | + Kalman filter: match against the **predicted** box | 90 | 494 | 57.8 | 51.2 | 47.3 |
| 1b | + drop boxes with score < 0.6 | 90 | **379** | 58.0 | 51.3 | 47.3 |
| 2 | + second matching round for low-score boxes (ByteTrack idea) | 90 | 416 | 57.9 | 51.1 | 47.6 |

339 people appear in these clips. Results with `max_age = 1` (before tuning) are also in `results/`
(stage 0: 728 switches, stage 1: 541).

### What I found
- **Motion prediction gives the biggest gain, almost all of it on one video.** With the same
  detections and the same tuning, the Kalman filter cuts ID switches by 39% (808 → 494). Nearly all
  of this comes from MOT17-13, filmed from a moving bus (495 → 184). On the other six videos together
  the count barely changes (313 → 310), and MOT17-11 gets worse (42 → 62).
- **Waiting longer helps more with prediction.** With `max_age` 1 → 90, IDF1 rises for both stages
  (stage 0: 53.9 → 55.0, stage 1: 54.7 → 57.8), but switches fall only for stage 1 (541 → 494).
  For stage 0 they rise (728 → 808): a waiting track that does not move can grab the wrong person.
- **Dropping low-score boxes helps more than a second matching round.** On these detections only
  about 2–12% of boxes per video score below 0.6 (counted from the detection files). The ByteTrack-style second round recovered
  499 missed detections, but added 337 false boxes and 37 ID switches compared with simply
  dropping those boxes. IDF1 did not improve (58.0 → 57.9).
- **Most switches left happen after a short disappearance.** Every switch was labelled by its likely
  cause (`results/stage*_val_tuned_switch_causes.txt`). The Kalman filter removed most *swaps*
  between nearby people (301 → 74), but not switches after a person was briefly not covered
  (*lost*: 278 → 269), which are now more than half. 250 of those 269 people came back within
  `max_age`, so waiting longer would not help (`results/stage1_val_tuned_lost_gaps.txt`).

### Fair evaluation
- **Half split.** Each training video is cut in the middle. Settings (`max_age`) are tuned on the
  first half; the chosen value is then run once on the second half. The selection rule (highest IDF1; a longer
  wait must win by more than 0.1) was fixed before looking at the numbers. Both stages were tuned
  the same way. Tuning tables: `results/tune_stage*_first_halves.txt`.
  (The untuned `max_age = 1` runs on the second halves were done earlier and are kept in `results/`.)
- **ID switches are always reported with IDF1**, because a tracker can cut switches by dropping
  tracks early.
- **Oracle test.** Feeding the ground-truth boxes (with IDs hidden) gives 0 missed and 0 false
  boxes on all 7 videos, so reading, writing and scoring work as expected. It also shows a real
  weakness: even with perfect boxes, IoU matching without prediction makes 612 switches, almost all
  on the moving-camera video MOT17-13.

### Limitations
- Only public FRCNN detections from MOT17 training videos; no test-set results.
- Seven short clips (second halves only), so a difference of a few switches may be noise.
- The Kalman noise values, the IoU limit 0.3 and the 0.6 / 0.5 thresholds of stage 2 were set by hand, not tuned.
- No appearance features yet, so a person who comes back after a short occlusion is often not
  recognised. On MOT17-11 the Kalman filter added switches (42 → 62); the cause is still open.
- The switch causes are rules on the box files, without images.
- These numbers are a study against my own baselines. They are not comparable with published
  trackers that use stronger private detectors.

## How it works

```
tracker/iou.py        IoU of two boxes in [left, top, width, height]
tracker/matching.py   IoU table + Hungarian matching (scipy), pairs below an IoU limit are dropped
tracker/stage0.py     track = last box; match by IoU; a track with no box waits up to max_age
tracker/kalman.py     constant-velocity Kalman filter, state [cx, cy, w, h, vx, vy, vw, vh]
tracker/stage1.py     predict every track, match the predicted boxes, update the filter
tracker/stage2.py     round 1: sure boxes (score >= 0.6), IoU >= 0.3;
                      round 2: tracks left vs unsure boxes, IoU >= 0.5;
                      an unsure box never starts a new track
tracker/io_mot.py     read det.txt / seqinfo.ini, write MOTChallenge results
tracker/switches.py   find every ID switch with TrackEval's rules and label it lost / swap / break
tests/                41 unit tests (IoU, matching, Kalman, file reading, all three stages, switches)
```

## Run it

Needs Python 3, numpy and scipy (pytest for the tests). No GPU and no images: the tracker only reads
the detection files.

```bash
python3 -m venv .venv --system-site-packages && source .venv/bin/activate
pip install numpy scipy pytest
python -m pytest -q                      # 41 tests

bash scripts/download_data.sh            # MOT17 labels + detections -> data/MOT17 (not in this repo)
python -m scripts.make_half_split        # first / second halves -> outputs/half/{train,val}
```

TrackEval is used for scoring. It is not a pip package, so clone it next to this repo, fix the old
numpy names it uses, and add it to the virtual environment:

```bash
git clone https://github.com/JonathonLuiten/TrackEval ../TrackEval
cd ../TrackEval && grep -rl -E "np\.(float|int|bool)\b" trackeval \
  | xargs -r sed -i -E 's/np\.float\b/float/g; s/np\.int\b/int/g; s/np\.bool\b/bool/g' && cd -
echo "$(cd ../TrackEval && pwd)" > "$(python -c 'import site; print(site.getsitepackages()[0])')/trackeval.pth"
```

Run a stage on all seven second halves and score it:

```bash
SEQS="MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN"
for s in $SEQS; do python -m scripts.run_tracker $s --stage 1 --max-age 90 --data outputs/half/val --out outputs/stage1_val; done
python -m scripts.evaluate stage1_val $SEQS --gt outputs/half/val
# row 1b: --stage 1 --min-score 0.6    row 2: --stage 2    (both with --max-age 90)
```

Other scripts: `scripts/tune_max_age.py` (tuning on the first halves), `scripts/make_oracle.py`
(oracle test input), `scripts/analyse_switches.py` and `scripts/lost_gaps.py` (failure analysis).
The report PDF is built from `report/report.html` with
`google-chrome --headless --no-pdf-header-footer --print-to-pdf=report/report.pdf report/report.html`.

## Data and licence

The code is under the MIT licence (see [LICENSE](LICENSE)). MOT17 is licensed CC BY-NC-SA 3.0
(non-commercial) and is **not** included: `scripts/download_data.sh` downloads it into `data/`, which
is git-ignored. Users must follow the MOT17 licence.
