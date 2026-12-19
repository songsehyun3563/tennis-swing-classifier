# scripts/p2_create_dataset.py
# Same as the provided version (30-frame windows, stride 15, 20% validation),
# except the train/val split is done per ORIGINAL video (data/groups.json),
# so clips cut from one recording never land in both train and val.

import json
import numpy as np

from common import TRAIN_DIR, ROOT, list_clips, load_groups, split_by_group, build_xy

OUTPUT_DIR = ROOT / "data" / "dataset"
SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42


def build_dataset():
    rng = np.random.default_rng(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    clips = list_clips(TRAIN_DIR)
    labels = {name: i for i, name in enumerate(clips)}

    X_tr, y_tr, X_va, y_va = [], [], [], []
    for name, paths in clips.items():
        tr, va = split_by_group(paths, groups, VAL_RATIO, rng)
        print(f"{name}: train clips {len(tr)} / val clips {len(va)}"
              f"  (val: {[p.stem for p in va]})")
        X, y, _ = build_xy(tr, labels[name], SEQ_LENGTH, STRIDE, "none"); X_tr += X; y_tr += y
        X, y, _ = build_xy(va, labels[name], SEQ_LENGTH, STRIDE, "none"); X_va += X; y_va += y

    np.save(OUTPUT_DIR / "X_train.npy", np.asarray(X_tr, np.float32))
    np.save(OUTPUT_DIR / "y_train.npy", np.asarray(y_tr, np.int64))
    np.save(OUTPUT_DIR / "X_val.npy", np.asarray(X_va, np.float32))
    np.save(OUTPUT_DIR / "y_val.npy", np.asarray(y_va, np.int64))
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("X_train:", np.shape(X_tr), " X_val:", np.shape(X_va), " labels:", labels)


if __name__ == "__main__":
    build_dataset()
