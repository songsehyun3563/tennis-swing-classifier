# scripts/p1_create_raw_keypoints.py
# Changed from the provided version: reads our own clips from data/raw_videos
# instead of downloading YouTube videos. Extraction settings are unchanged.
#
#   data/raw_videos/train/<class>/*.mp4  ->  data/raw_keypoints/<class>/*.npz   (friends)
#   data/raw_videos/test/<class>/*.mp4   ->  data/test_keypoints/<class>/*.npz  (me)

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
OUT_DIRS = {
    "train": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
}

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


def extract_3d_keypoints(video_path, out_path):
    cap = cv2.VideoCapture(str(video_path))
    rows, frame_idx, missed = [], 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append({"frame": frame_idx, "landmark": i,
                             "x": lm.x, "y": -lm.y, "z": lm.z,
                             "visibility": lm.visibility})
        else:
            missed += 1
        frame_idx += 1
    cap.release()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=pd.DataFrame(rows).to_numpy())
    print(f"{video_path.name}: {frame_idx} frames, no person in {missed} -> {out_path}")
    return frame_idx, missed


def main():
    log = []
    for split, out_dir in OUT_DIRS.items():
        for class_dir in sorted((RAW_VIDEO_DIR / split).glob("*")):
            if not class_dir.is_dir():
                continue
            for video in sorted(class_dir.glob("*.mp4")):
                out_path = out_dir / class_dir.name / f"{video.stem}.npz"
                total, missed = extract_3d_keypoints(video, out_path)
                log.append([split, class_dir.name, video.stem, total, missed])

    os.makedirs(ROOT / "results", exist_ok=True)
    pd.DataFrame(log, columns=["split", "class", "clip", "frames", "missed_frames"]) \
        .to_csv(ROOT / "results" / "extraction_log.csv", index=False)
    print("Saved results/extraction_log.csv")


if __name__ == "__main__":
    main()
