# Per-class evaluation

Model: YOLO11s, best tuning run (iteration 5). Image size 640.

| Split | Class | Boxes | mAP50 | mAP50-95 | Found at 0.25 confidence |
|---|---|---|---|---|---|
| Validation | Car | 143 | 0.847 | 0.663 | 118 |
| Validation | Other Car | 11 | 0.006 | 0.003 | 0 |
| Validation | Safety car | 1 | 1.000 | 0.600 | 0 |
| Test | Car | 77 | 0.887 | 0.681 | 64 |
| Test | Other Car | 1 | 1.000 | 0.600 | 0 |
| Test | Safety car | 2 | 0.000 | 0.000 | 0 |

"Found" means detected with the correct class. Full numbers are in `per_class.csv`.

## Findings

**The model detects F1 cars but not the other two classes.** At 0.25 confidence it finds about 83% of the cars in both splits and none of the 15 rare objects with the correct class.

**The 0.94 mAP50 from training is misleading.** It is the average of Car (0.88) and Safety car (1.00), and the validation set has only one Safety car. The model ranks that box correctly, but with a confidence of 0.012, so it would never be detected in practice.

**The same box explains the low recall of 0.42.** Recall is 0.84 for Car and 0 for Safety car, which averages to 0.42.

**Tuning scores probably depend on this box too.** Of the 19 runs, 9 have an mAP50 of 0.93 to 0.94 and 9 have 0.43 to 0.46, which fits one class switching between 1 and 0. The selected hyperparameters may therefore not be the best ones for detecting cars.

**Some images were skipped.** Ultralytics ignores images whose labels mix polygons and boxes: 37 training, 5 validation and 1 test image. Ten of the 11 "Other Car" validation boxes are in one of them. `src/fix_labels.py` converts all labels to boxes, and the table above uses the converted labels. `per_class_original_labels.csv` has the results without the conversion.

## Limitations

- The rare classes have 1 to 11 boxes per split, too few for a reliable score.
- All images come from one Grand Prix, and the splits share the same videos.
- The model was trained before the labels were converted.

## Reproduce

```
python src/fix_labels.py f1-detection-2026-3 f1-detection-2026-3-boxes
python src/evaluate.py --weights best.pt --data f1-detection-2026-3-boxes/data.yaml
```

Evaluated with Ultralytics 8.4.251 and PyTorch 2.4.1 on CPU.
