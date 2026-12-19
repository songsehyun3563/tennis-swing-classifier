"""Shared helpers for the tennis stroke project (TennisPose).

Keeps data loading, splitting, windowing, normalization and models in one place
so that p2 / p5 / p6 all treat the data the same way.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "raw_keypoints"     # <class>/<clip>.npz  (friends)
TEST_DIR = ROOT / "data" / "test_keypoints"     # <class>/<clip>.npz  (me)
GROUPS_PATH = ROOT / "data" / "groups.json"     # clip name -> original source video
RESULTS_DIR = ROOT / "results"

N_JOINTS = 33
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24


# ---------------------------------------------------------------- loading
def load_keypoints(path):
    """Return (T, 33, 3). Accepts p1 .npz (T*33, 6) or processed .npy (T, 33, 3)."""
    path = Path(path)
    if path.suffix == ".npy":
        motion = np.load(path)
        if motion.ndim == 3 and motion.shape[1:] == (N_JOINTS, 3):
            return motion.astype(np.float32)
        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    data = np.load(path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    seq = []
    for _, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        seq.append(g[["x", "y", "z"]].values.astype(np.float32))
    return np.asarray(seq, dtype=np.float32)


def list_clips(base_dir):
    """{class_name: [paths]} for every class folder under base_dir."""
    out = {}
    for d in sorted(p for p in Path(base_dir).iterdir() if p.is_dir()):
        out[d.name] = sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))
    return out


def load_groups():
    if GROUPS_PATH.exists():
        with open(GROUPS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def group_of(path, groups):
    """Clips cut from the same original video share a group (default: own name)."""
    return groups.get(Path(path).stem, Path(path).stem)


# ---------------------------------------------------------------- split
def split_by_group(paths, groups, val_ratio, rng):
    """Split clips so that one original video never appears in both train and val."""
    by_group = {}
    for p in paths:
        by_group.setdefault(group_of(p, groups), []).append(p)
    names = sorted(by_group)
    rng.shuffle(names)
    if len(names) < 2:
        raise ValueError("Each class needs clips from at least two source videos.")
    n_val = min(max(1, round(len(names) * val_ratio)), len(names) - 1)
    val_names, train_names = names[:n_val], names[n_val:]
    train = [p for n in train_names for p in by_group[n]]
    val = [p for n in val_names for p in by_group[n]]
    return train, val


def angle_of(group):
    """Camera angle of an original video: friend1 was filmed from the back, friend2 from the side."""
    return "side" if group.startswith("friend2") else "back"


def split_by_group_strat(paths, groups, val_ratio, rng):
    """Group split that keeps every camera angle in train.
    Only angles with 2+ source videos can give a video to val, so an angle that has a
    single source video (e.g. side serve) is never moved out of training."""
    by_group = {}
    for p in paths:
        by_group.setdefault(group_of(p, groups), []).append(p)
    per_angle = {}
    for g in by_group:
        per_angle.setdefault(angle_of(g), []).append(g)
    eligible = sorted(g for a, gs in per_angle.items() if len(gs) >= 2 for g in gs)
    rng.shuffle(eligible)
    n_val = min(max(1, round(len(by_group) * val_ratio)), len(eligible))
    val_names = []
    for g in eligible:                      # never take the last video of an angle
        if len(val_names) == n_val:
            break
        a = angle_of(g)
        if sum(angle_of(x) == a for x in by_group if x not in val_names) > 1:
            val_names.append(g)
    train = [p for g in sorted(by_group) if g not in val_names for p in by_group[g]]
    val = [p for g in val_names for p in by_group[g]]
    return train, val


# ---------------------------------------------------------------- features
def rotate_to_body(motion, n_frames=None):
    """Rotate the clip about the vertical (y) axis so the mean hip line (left -> right)
    points along +x. MediaPipe world coordinates are camera-oriented, so the same swing
    filmed from the back and from the side gives rotated coordinates; this undoes that."""
    ref = motion if n_frames is None else motion[:n_frames]   # whole clip, or only the starting stance
    hip = (ref[:, R_HIP] - ref[:, L_HIP]).mean(0)
    ang = np.arctan2(hip[2], hip[0])            # angle of hip line in the x-z (ground) plane
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return motion @ R.T


def scale_by_torso(motion):
    mid_sh = (motion[:, L_SHOULDER] + motion[:, R_SHOULDER]) / 2
    mid_hip = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1).mean()
    return motion / max(torso, 1e-6)


def normalize(motion, mode="none"):
    """mode: none | scale | rotate | rotate_scale
    - scale : divide by mean torso length (body-size differences)
    - rotate: turn every clip to face the same way (camera-angle differences)"""
    if mode == "none":
        return motion
    if mode == "scale":
        return scale_by_torso(motion)
    if mode == "rotate":
        return rotate_to_body(motion)
    if mode == "rotate_start":                     # direction of the first 10 frames (ready stance)
        return rotate_to_body(motion, n_frames=10)
    if mode == "rotate_scale":
        return scale_by_torso(rotate_to_body(motion))
    raise ValueError(mode)


def resample(motion, length):
    """Linearly resample (T, 33, 3) to (length, 33, 3)."""
    T = len(motion)
    src = np.linspace(0, T - 1, length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None, None]
    return (motion[lo] * (1 - w) + motion[hi] * w).astype(np.float32)


def make_windows(motion, seq_len, stride):
    """(T,33,3) -> list of (seq_len, 99). Short clips are resampled to one window."""
    if len(motion) < 2:
        return []
    if len(motion) < seq_len:
        return [resample(motion, seq_len).reshape(seq_len, -1)]
    return [motion[s:s + seq_len].reshape(seq_len, -1)
            for s in range(0, len(motion) - seq_len + 1, stride)]


def build_xy(paths, label, seq_len, stride, norm):
    X, y, owner = [], [], []
    for p in paths:
        m = normalize(load_keypoints(p), norm)
        for w in make_windows(m, seq_len, stride):
            X.append(w); y.append(label); owner.append(str(p))
    return X, y, owner


# ---------------------------------------------------------------- models
class ActionMLP(nn.Module):
    """Baseline MLP (same layers as p3). dropout=0 reproduces the provided baseline."""
    def __init__(self, seq_len=30, num_classes=3, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * 99, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D-CNN over time: each frame is a 99-dim vector, kernels slide along the time axis."""
    def __init__(self, seq_len=30, num_classes=3, dropout=0.0, ch=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(99, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch, num_classes))

    def forward(self, x):                 # x: (B, T, 99)
        return self.head(self.features(x.transpose(1, 2)))


class ActionGRU(nn.Module):
    """GRU reads the frames in order; the last hidden state summarises the swing."""
    def __init__(self, seq_len=30, num_classes=3, dropout=0.0, hidden=64):
        super().__init__()
        self.gru = nn.GRU(99, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}


def count_params(model):
    return sum(p.numel() for p in model.parameters())
