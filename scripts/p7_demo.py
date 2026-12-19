# scripts/p7_demo.py
# Demo video: plays the TEST clips (never used for training/validation) and draws the
# final model's prediction on every frame.
#   - live label = prediction of the 2-second (60-frame) window around the current frame
#   - bars       = softmax confidence of each class for that window
#   - clip result = average of the clip's 3 windows (stride 15), same as p6 evaluation
#   - red frame  = the live label is wrong at that moment
#
# Usage (from the scripts folder):
#   python p7_demo.py                                   # final model E7_strat
#   python p7_demo.py --ckpt E6_rotstart --norm rotate_start --out ../results/demo_E6.mp4
# Output: results/demo.mp4 (raw videos are NOT in the GitHub repo; put the test videos in
#         data/raw_videos/test/<class>/ to run this)

import argparse, subprocess, shutil
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

from common import ROOT, TRAIN_DIR, TEST_DIR, MODELS, list_clips, load_keypoints, normalize, make_windows

W, H, PANEL = 1280, 720, 380
COL = {"backhand": (66, 133, 244), "forehand": (52, 168, 83), "serve": (251, 188, 5)}
RED, GREEN, INK, BG = (220, 50, 47), (40, 170, 90), (235, 240, 245), (18, 26, 36)
ORDER = ["forehand_back", "backhand_back", "serve_back", "forehand_side", "backhand_side", "serve_side"]


def font(size, bold=True):
    for f in (["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold
              else ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_BIG, F_MID, F_SM, F_XS = font(46), font(26), font(20), font(16, False)


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", default="E7_strat")
    a.add_argument("--model", default="mlp")
    a.add_argument("--seq_len", type=int, default=60)
    a.add_argument("--norm", default="rotate_start")
    a.add_argument("--slow", default="me_serve_side_03", help="clip replayed at half speed ('' = none)")
    a.add_argument("--out", default=str(ROOT / "results" / "demo.mp4"))
    a.add_argument("--cards", action="store_true", help="add title / end cards (off by default)")
    return a.parse_args()


def predict(model, motion, seq_len):
    """Per-frame softmax (window centred on the frame) and the clip-level average."""
    n = len(motion)
    starts = [min(max(t - seq_len // 2, 0), n - seq_len) for t in range(n)]
    X = torch.from_numpy(np.stack([motion[s:s + seq_len] for s in starts]).reshape(n, seq_len, -1).astype(np.float32))
    X3 = torch.from_numpy(np.asarray(make_windows(motion, seq_len, 15), np.float32))
    with torch.no_grad():
        return torch.softmax(model(X), 1).numpy(), torch.softmax(model(X3), 1).numpy().mean(0)


def fit(frame):
    """Letterbox a video frame into the (W-PANEL) x H area."""
    h, w = frame.shape[:2]; s = min((W - PANEL) / w, H / h)
    img = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H, W - PANEL, 3), BG[::-1], np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - PANEL - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def panel(names, prob, true, clip_prob, show_clip, title, tag):
    im = Image.new("RGB", (PANEL, H), BG); d = ImageDraw.Draw(im)
    d.text((24, 22), title, font=F_SM, fill=INK)
    d.text((24, 50), tag, font=F_XS, fill=(150, 165, 180))
    pred = names[int(prob.argmax())]; ok = pred == true
    d.text((24, 100), "PREDICTION", font=F_XS, fill=(150, 165, 180))
    d.text((24, 122), pred.upper(), font=F_BIG, fill=COL[pred])
    d.text((24, 180), "correct" if ok else "WRONG", font=F_MID, fill=GREEN if ok else RED)
    y = 250
    d.text((24, y - 30), "confidence (2-second window)", font=F_XS, fill=(150, 165, 180))
    for i, n in enumerate(names):
        d.text((24, y + i * 62), n, font=F_SM, fill=INK)
        d.rectangle([24, y + i * 62 + 28, PANEL - 24, y + i * 62 + 46], fill=(40, 52, 66))
        d.rectangle([24, y + i * 62 + 28, 24 + int((PANEL - 48) * prob[i]), y + i * 62 + 46], fill=COL[n])
        d.text((PANEL - 80, y + i * 62), f"{prob[i]:.2f}", font=F_SM, fill=INK)
    d.text((24, 470), f"TRUE LABEL: {true.upper()}", font=F_SM, fill=INK)
    if show_clip:
        cp = names[int(clip_prob.argmax())]; cok = cp == true
        d.rectangle([24, 520, PANEL - 24, 640], outline=GREEN if cok else RED, width=3)
        d.text((40, 532), "CLIP RESULT", font=F_XS, fill=(150, 165, 180))
        d.text((40, 556), cp.upper(), font=F_MID, fill=COL[cp])
        d.text((40, 596), f"conf {clip_prob.max():.2f}  " + ("correct" if cok else "WRONG"),
               font=F_SM, fill=GREEN if cok else RED)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR), ok


def card(lines):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    y = H // 2 - 40 * len(lines) // 2
    for txt, f, c in lines:
        w = d.textlength(txt, font=f); d.text(((W - w) / 2, y), txt, font=f, fill=c); y += f.size + 24
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main():
    a = parse()
    names = list(list_clips(TRAIN_DIR)); model = MODELS[a.model](seq_len=a.seq_len, num_classes=len(names), dropout=0.0)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{a.ckpt}.pth", map_location="cpu")); model.eval()
    tests = {p.stem: (p, c) for c, ps in list_clips(TEST_DIR).items() for p in ps}
    clips = sorted(tests, key=lambda s: (ORDER.index(s.split("_", 1)[1].rsplit("_", 1)[0]), s))
    vid_dir = ROOT / "data" / "raw_videos" / "test"
    tmp = str(ROOT / "results" / "_demo_tmp.mp4")
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))

    title = card([("Tennis swing classifier", F_BIG, INK), ("FOREHAND  ·  BACKHAND  ·  SERVE", F_MID, (150, 165, 180)),
                  ("unseen test clips (a different player, place and day)", F_SM, (150, 165, 180))])
    if a.cards:
        for _ in range(75): out.write(title)

    n_ok = n_frames = n_clip_ok = 0
    plays = [(s, 1) for s in clips] + ([(a.slow, 2)] if a.slow in tests else [])
    for k, (stem, rep) in enumerate(plays):
        path, true = tests[stem]
        motion = normalize(load_keypoints(path), a.norm)
        probs, clip_prob = predict(model, motion, a.seq_len)
        cap = cv2.VideoCapture(str(vid_dir / true / f"{stem}.mp4")); t = 0
        view = "back camera" if "_back_" in stem else "side camera"
        tag = f"{view}" + ("  |  slow replay x0.5" if rep == 2 else "") + f"  |  clip {min(k + 1, len(clips))}/{len(clips)}"
        while True:
            ok, frame = cap.read()
            if not ok: break
            p = probs[min(t, len(probs) - 1)]
            side, right = panel(names, p, true, clip_prob, t >= len(probs) - 30, stem, tag)
            left = fit(frame)
            if not right: cv2.rectangle(left, (4, 4), (W - PANEL - 5, H - 5), RED[::-1], 10)
            img = np.hstack([left, side])
            for _ in range(rep): out.write(img)
            if rep == 1: n_frames += 1; n_ok += right
            t += 1
        cap.release()
        if rep == 1: n_clip_ok += names[int(clip_prob.argmax())] == true

    end = card([(f"clip result: {n_clip_ok}/{len(clips)} correct", F_BIG, INK),
                (f"live 2-second label correct on {100 * n_ok / n_frames:.0f}% of frames", F_MID, (150, 165, 180)),
                ("red frame = the model is wrong at that moment", F_SM, (150, 165, 180))])
    if a.cards:
        for _ in range(75): out.write(end)
    out.release()

    if shutil.which("ffmpeg"):   # H.264 plays everywhere (E-class, phones)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", a.out], check=True)
        (ROOT / "results" / "_demo_tmp.mp4").unlink()
    else:
        shutil.move(tmp, a.out)
    print(f"saved {a.out}  (clips {n_clip_ok}/{len(clips)}, live frames {n_ok}/{n_frames})")


if __name__ == "__main__":
    main()
