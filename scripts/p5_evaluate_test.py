# scripts/p5_evaluate_test.py
# Added: evaluates the baseline (checkpoints/best_mlp.pth) on ALL test clips at once.
# Video-level prediction = average of window probabilities (same rule as p4).
# Saves: results/baseline_confusion_matrix.png, results/baseline_test_predictions.csv

import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from common import ROOT, TEST_DIR, RESULTS_DIR, list_clips, load_keypoints, make_windows
from p3_train_mlp import ActionMLP

SEQ_LENGTH, STRIDE = 30, 15


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()

    rows = []
    for cls, paths in list_clips(TEST_DIR).items():
        for p in paths:
            X = np.asarray(make_windows(load_keypoints(p), SEQ_LENGTH, STRIDE), np.float32)
            with torch.no_grad():
                prob = torch.softmax(model(torch.from_numpy(X)), 1).mean(0).numpy()
            pred = int(prob.argmax())
            angle = "back" if "_back_" in p.stem else "side" if "_side_" in p.stem else "-"
            rows.append({"clip": p.stem, "angle": angle, "true": cls,
                         "pred": names[pred], "confidence": round(float(prob[pred]), 3),
                         **{f"p_{n}": round(float(prob[i]), 3) for i, n in enumerate(names)}})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "baseline_test_predictions.csv", index=False)
    acc = (df.true == df.pred).mean()
    print(df.to_string(index=False))
    print(f"\nTest accuracy (video-level): {acc:.3f}")
    for a, g in df.groupby("angle"):
        print(f"  {a}: {(g.true == g.pred).mean():.3f}  ({len(g)} clips)")
    print(classification_report(df.true, df.pred, labels=names, zero_division=0))

    cm = confusion_matrix(df.true, df.pred, labels=names)
    ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap="Blues")
    plt.title(f"Baseline MLP - test (acc {acc:.2f})")
    plt.savefig(RESULTS_DIR / "baseline_confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("Saved results/baseline_confusion_matrix.png")


if __name__ == "__main__":
    main()
