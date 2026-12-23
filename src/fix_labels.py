"""Copy a YOLO dataset and convert polygon labels to bounding boxes.

Ultralytics skips every image whose label file mixes polygons and boxes.
Converting all labels to boxes keeps those images. With --single-class,
every object also gets class 0 and data.yaml lists that one class.

Examples:
    python src/fix_labels.py f1-detection-2026-3 f1-detection-2026-3-boxes
    python src/fix_labels.py f1-detection-2026-3 f1-detection-2026-3-car --single-class car
"""

import argparse
import shutil
from pathlib import Path

import yaml


def to_box(line, single_class=False):
    """Convert one label line to 'class x_center y_center width height'."""
    cls, *values = line.split()
    if single_class:
        cls = "0"
    if len(values) == 4:
        return " ".join([cls, *values])
    xs = [float(v) for v in values[0::2]]
    ys = [float(v) for v in values[1::2]]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--single-class", metavar="NAME",
                        help="merge all classes into one class with this name")
    args = parser.parse_args()

    shutil.copytree(args.source, args.target, ignore=shutil.ignore_patterns("*.cache"))
    files = list(args.target.glob("*/labels/*.txt"))
    for path in files:
        lines = path.read_text().splitlines()
        boxes = [to_box(line, bool(args.single_class)) for line in lines if line.strip()]
        path.write_text("".join(f"{box}\n" for box in boxes))

    if args.single_class:
        config_path = args.target / "data.yaml"
        config = yaml.safe_load(config_path.read_text())
        config.update(nc=1, names=[args.single_class])
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Converted {len(files)} label files in {args.target}")


if __name__ == "__main__":
    main()
