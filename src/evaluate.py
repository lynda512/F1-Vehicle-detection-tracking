"""Report per-class detection results on the validation and test sets.

Example:
    python src/evaluate.py --weights best.pt --data f1-detection-2026-3/data.yaml
"""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

CONF = 0.25
FIELDS = [
    "split", "class", "boxes", "precision", "recall", "mAP50", "mAP50-95",
    f"found_at_{CONF}", f"wrong_class_at_{CONF}", f"missed_at_{CONF}",
]


def evaluate(model, data, split, out, imgsz):
    """Evaluate one split and return a row per class plus the class average."""
    settings = dict(
        data=data, split=split, imgsz=imgsz, workers=0,
        project=str(out.resolve() / "runs"), name=split, exist_ok=True, verbose=False,
    )
    # Average precision needs the low-confidence predictions too.
    metrics = model.val(conf=0.001, plots=False, **settings)
    # Count found and missed boxes at a realistic threshold in a second pass.
    # Rows are predictions and columns are true classes; the last row is "missed".
    counts = model.val(conf=CONF, plots=True, **settings)
    matrix = counts.confusion_matrix.matrix
    rows = []
    for i, c in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        boxes, found, missed = matrix[:, c].sum(), matrix[c, c], matrix[-1, c]
        rows.append([
            split, model.names[int(c)], int(boxes), p, r, ap50, ap,
            int(found), int(boxes - found - missed), int(missed),
        ])
    totals = [sum(row[k] for row in rows) for k in (2, 7, 8, 9)]
    rows.append([split, "average", totals[0], *metrics.box.mean_results(), *totals[1:]])

    # The plot format (PNG or SVG) depends on the Ultralytics version.
    for plot in Path(counts.save_dir).glob("confusion_matrix.*"):
        plot.replace(out / f"confusion_matrix_{split}{plot.suffix}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True, help="path to data.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    rows = []
    for split in ("val", "test"):
        rows += evaluate(model, args.data, split, args.out, args.imgsz)
    rows = [[f"{v:.3f}" if isinstance(v, float) else v for v in row] for row in rows]

    with open(args.out / "per_class.csv", "w", newline="") as f:
        csv.writer(f).writerows([FIELDS, *rows])
    for row in [FIELDS, *rows]:
        print(" | ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
