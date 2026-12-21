"""Copy a YOLO dataset and convert polygon labels to bounding boxes.

Ultralytics skips every image whose label file mixes polygons and boxes.
Converting all labels to boxes keeps those images.

Example:
    python src/fix_labels.py f1-detection-2026-3 f1-detection-2026-3-boxes
"""

import argparse
import shutil
from pathlib import Path


def to_box(line):
    """Convert one label line to 'class x_center y_center width height'."""
    cls, *values = line.split()
    if len(values) == 4:
        return line.strip()
    xs = [float(v) for v in values[0::2]]
    ys = [float(v) for v in values[1::2]]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()

    shutil.copytree(args.source, args.target, ignore=shutil.ignore_patterns("*.cache"))
    files = list(args.target.glob("*/labels/*.txt"))
    for path in files:
        lines = [to_box(line) for line in path.read_text().splitlines() if line.strip()]
        path.write_text("".join(f"{line}\n" for line in lines))
    print(f"Converted {len(files)} label files in {args.target}")


if __name__ == "__main__":
    main()
