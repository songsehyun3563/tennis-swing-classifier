# scripts/p6_experiment.py
# One experiment = one setting run with several seeds (mean ± std), so that a
# difference between experiments is not just luck of one run.
#
# Example (each line is one row of the experiment table):
#   python scripts/p6_experiment.py --name E0_baseline  --model mlp
#   python scripts/p6_experiment.py --name E1_seq60     --model mlp --seq_len 60 --stride 30
#   python scripts/p6_experiment.py --name E2_cnn       --model cnn --seq_len 60 --stride 30
#
# Outputs: results/experiments.csv (one row appended per run),
#          results/<name>/confusion_matrix.png, test_predictions.csv, curves.png
#          checkpoints/<name>.pth (model of the first seed, used for the demo)

import argparse, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from common import (ROOT, TRAIN_DIR, TEST_DIR, RESULTS_DIR, MODELS, list_clips, load_groups,
                    split_by_group, split_by_group_strat, build_xy, load_keypoints, normalize, make_windows, count_params)


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--model", default="mlp", choices=list(MODELS))
    a.add_argument("--seq_len", type=int, default=30)
    a.add_argument("--stride", type=int, default=15)
    a.add_argument("--norm", default="none", choices=["none", "scale", "rotate", "rotate_start", "rotate_scale"])
    a.add_argument("--dropout", type=float, default=0.0)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--lr", type=float, default=0.001)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a.add_argument("--split_seed", type=int, default=42)
    a.add_argument("--split", default="random", choices=["random", "strat"],
                   help="random: original group split / strat: keep every camera angle in train")
    a.add_argument("--note", default="")
    return a.parse_args()


def predict_clip(model, path, args):
    m = normalize(load_keypoints(path), args.norm)
    X = torch.from_numpy(np.asarray(make_windows(m, args.seq_len, args.stride), np.float32))
    with torch.no_grad():
        return torch.softmax(model(X), 1).mean(0).numpy()


def run_seed(seed, data, args, n_cls):
    torch.manual_seed(seed); np.random.seed(seed)
    (Xtr, ytr), (Xva, yva) = data
    tr = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=args.batch, shuffle=True)
    model = MODELS[args.model](seq_len=args.seq_len, num_classes=n_cls, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva)

    best = (-1, 1e9); best_state = None; curve = []
    for ep in range(args.epochs):
        model.train(); correct = 0
        for X, y in tr:
            opt.zero_grad(); out = model(X); loss = loss_fn(out, y); loss.backward(); opt.step()
            correct += (out.argmax(1) == y).sum().item()
        model.eval()
        with torch.no_grad():
            out = model(Xva_t); vloss = loss_fn(out, yva_t).item()
            vacc = (out.argmax(1) == yva_t).float().mean().item()
        tacc = correct / len(ytr)
        curve.append((tacc, vacc, vloss))
        if (vacc, -vloss) > (best[0], -best[1]):          # best val acc, then lower val loss
            best = (vacc, vloss)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_train = tacc
    model.load_state_dict(best_state); model.eval()
    return model, best_train, best[0], curve


def main():
    args = parse()
    out_dir = RESULTS_DIR / args.name; out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)

    clips = list_clips(TRAIN_DIR); names = list(clips); n_cls = len(names)
    groups = load_groups(); rng = np.random.default_rng(args.split_seed)
    Xtr, ytr, Xva, yva = [], [], [], []
    for i, n in enumerate(names):
        splitter = split_by_group_strat if args.split == "strat" else split_by_group
        tr, va = splitter(clips[n], groups, 0.2, rng)
        print(f"  {n}: train {[p.stem for p in tr]}\n  {' '*len(n)}  val   {[p.stem for p in va]}")
        X, y, _ = build_xy(tr, i, args.seq_len, args.stride, args.norm); Xtr += X; ytr += y
        X, y, _ = build_xy(va, i, args.seq_len, args.stride, args.norm); Xva += X; yva += y
    data = ((np.asarray(Xtr, np.float32), np.asarray(ytr, np.int64)),
            (np.asarray(Xva, np.float32), np.asarray(yva, np.int64)))
    print(f"[{args.name}] input tensor: train {data[0][0].shape}, val {data[1][0].shape}")

    test = [(p, names.index(c)) for c, ps in list_clips(TEST_DIR).items() for p in ps]
    res = []; cm_total = np.zeros((n_cls, n_cls), int); pred_rows = []
    for k, seed in enumerate(args.seeds):
        model, tr_acc, va_acc, curve = run_seed(seed, data, args, n_cls)
        if k == 0:
            torch.save(model.state_dict(), ROOT / "checkpoints" / f"{args.name}.pth")
            c = np.array(curve)
            plt.figure(figsize=(6, 3.5)); plt.plot(c[:, 0], label="train acc"); plt.plot(c[:, 1], label="val acc")
            plt.xlabel("epoch"); plt.ylim(0, 1.05); plt.legend(); plt.title(f"{args.name} (seed {seed})")
            plt.savefig(out_dir / "curves.png", dpi=150, bbox_inches="tight"); plt.close()
        t_true, t_pred = [], []
        for p, label in test:
            prob = predict_clip(model, p, args); pred = int(prob.argmax())
            t_true.append(label); t_pred.append(pred)
            pred_rows.append({"seed": seed, "clip": p.stem, "true": names[label], "pred": names[pred],
                              "confidence": round(float(prob[pred]), 3)})
        t_true, t_pred = np.array(t_true), np.array(t_pred)
        cm_total += confusion_matrix(t_true, t_pred, labels=range(n_cls))
        back = np.array(["_back_" in p.stem for p, _ in test])
        res.append({"train": tr_acc, "val": va_acc, "test": (t_true == t_pred).mean(),
                    "back": (t_true == t_pred)[back].mean() if back.any() else np.nan,
                    "side": (t_true == t_pred)[~back].mean() if (~back).any() else np.nan,
                    **{f"recall_{n}": ((t_pred == i) & (t_true == i)).sum() / max((t_true == i).sum(), 1)
                       for i, n in enumerate(names)}})
        print(f"  seed {seed}: train {tr_acc:.3f}  val {va_acc:.3f}  test {res[-1]['test']:.3f}")

    pd.DataFrame(pred_rows).to_csv(out_dir / "test_predictions.csv", index=False)
    ConfusionMatrixDisplay(cm_total, display_labels=names).plot(cmap="Blues")
    plt.title(f"{args.name} - test, sum of {len(args.seeds)} seeds")
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()

    df = pd.DataFrame(res)
    n_params = count_params(MODELS[args.model](seq_len=args.seq_len, num_classes=n_cls, dropout=args.dropout))
    row = {"name": args.name, "model": args.model, "seq_len": args.seq_len, "stride": args.stride,
           "norm": args.norm, "dropout": args.dropout, "params": n_params,
           "input": f"(N,{args.seq_len},99)", "n_train_windows": len(ytr),
           **{f"{c}_mean": round(df[c].mean(), 3) for c in df.columns},
           **{f"{c}_std": round(df[c].std(ddof=0), 3) for c in ["train", "val", "test"]},
           "seeds": " ".join(map(str, args.seeds)), "note": args.note,
           "time": time.strftime("%m-%d %H:%M")}
    csv = RESULTS_DIR / "experiments.csv"
    pd.concat([pd.read_csv(csv), pd.DataFrame([row])] if csv.exists() else [pd.DataFrame([row])]) \
        .to_csv(csv, index=False)
    print(f"\n[{args.name}] test {row['test_mean']:.3f} ± {row['test_std']:.3f}"
          f"  (back {row['back_mean']:.3f} / side {row['side_mean']:.3f})  -> results/experiments.csv")


if __name__ == "__main__":
    main()
