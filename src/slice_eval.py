import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .metrics import threshold_metrics


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"
TAU = 0.081


def load_predictions(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "path": r["path"],
                    "label": int(r["label"]),
                    "score": float(r["score"]),
                }
            )
    return rows


def sample_frames_bgr(path: str, num_frames: int = 8, size: int = 224):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 1
    idx = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((size, size, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (size, size))
        frames.append(frame)
    cap.release()
    return np.stack(frames)


def clip_features(path: str):
    """Для одного клипа: средние colorness/brightness/sharpness."""
    frames = sample_frames_bgr(path)
    hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames])
    sharps = [
        cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        for f in frames
    ]
    return {
        "colorness": float(hsv[..., 1].astype(np.float32).mean()),
        "brightness": float(hsv[..., 2].astype(np.float32).mean()),
        "sharpness": float(np.mean(sharps)),
    }


def metric_block(rows, tau: float):
    """Описание slice + confusion-derived метрики при tau.

    Confusion-блок и AUC берутся из общего хелпера `threshold_metrics`;
    дополнительно к ним считаются только slice-специфичные дескрипторы:
    n_total, n_pos, n_neg, mean_score_pos, mean_score_neg.
    """
    if not rows:
        return None
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    s = np.array([r["score"] for r in rows], dtype=np.float64)

    P = int((y == 1).sum())
    N = int((y == 0).sum())
    m = threshold_metrics(y, s, tau, include_auc=True)

    return {
        "n_total": int(P + N),
        "n_pos": P,
        "n_neg": N,
        "mean_score_pos": float(s[y == 1].mean()) if P > 0 else float("nan"),
        "mean_score_neg": float(s[y == 0].mean()) if N > 0 else float("nan"),
        **{k: m[k] for k in [
            "tp", "fp", "tn", "fn",
            "precision", "recall", "fpr", "f1", "accuracy", "roc_auc",
        ]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions",
        default=str(ROOT / "runs" / EXP / "predictions_test.csv"),
    )
    ap.add_argument("--data_root", default=str(ROOT / "data" / "RWF-2000"))
    ap.add_argument(
        "--out_features", default=str(ROOT / "reports" / "slice_features.csv")
    )
    ap.add_argument(
        "--out_metrics", default=str(ROOT / "reports" / "slice_metrics.csv")
    )
    ap.add_argument("--tau", type=float, default=TAU)
    args = ap.parse_args()

    rows = load_predictions(Path(args.predictions))
    data_root = Path(args.data_root)
    print(f"computing features for {len(rows)} clips...")

    t0 = time.time()
    feats = [{**r, **clip_features(str(data_root / r["path"]))} for r in rows]
    print(f"features computed in {time.time() - t0:.0f}s")

    # Сохраняем покликовые признаки.
    Path(args.out_features).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_features, "w", newline="") as fcsv:
        w = csv.DictWriter(
            fcsv,
            fieldnames=["path", "label", "score", "colorness", "brightness", "sharpness"],
        )
        w.writeheader()
        for r in feats:
            w.writerow(
                {
                    "path": r["path"],
                    "label": r["label"],
                    "score": f"{r['score']:.6f}",
                    "colorness": f"{r['colorness']:.4f}",
                    "brightness": f"{r['brightness']:.4f}",
                    "sharpness": f"{r['sharpness']:.4f}",
                }
            )
    print(f"wrote: {args.out_features}")

    # Бинирование. Colorness - фиксированный порог (ч/б ~ S < 8 на 0..255).
    # Brightness и sharpness - терцили внутри текущей выборки.
    color_bw_thr = 8.0
    b_low, b_high = np.quantile([r["brightness"] for r in feats], [1 / 3, 2 / 3])
    s_low, s_high = np.quantile([r["sharpness"] for r in feats], [1 / 3, 2 / 3])

    def color_bucket(v):
        return "bw" if v < color_bw_thr else "color"

    def bright_bucket(v):
        if v < b_low:
            return "dark"
        if v < b_high:
            return "mid"
        return "bright"

    def sharp_bucket(v):
        if v < s_low:
            return "low_sharp"
        if v < s_high:
            return "mid_sharp"
        return "high_sharp"

    slice_defs = [
        ("colorness", color_bucket, ["bw", "color"]),
        ("brightness", bright_bucket, ["dark", "mid", "bright"]),
        ("sharpness", sharp_bucket, ["low_sharp", "mid_sharp", "high_sharp"]),
    ]

    metrics_rows = [{
        "slice_kind": "overall", "slice_value": "all",
        **metric_block(feats, tau=args.tau),
    }]
    for kind, bucket_fn, order in slice_defs:
        for v in order:
            m = metric_block([r for r in feats if bucket_fn(r[kind]) == v], tau=args.tau)
            if m is None:
                continue
            metrics_rows.append({"slice_kind": kind, "slice_value": v, **m})

    fieldnames = [
        "slice_kind", "slice_value", "n_total", "n_pos", "n_neg",
        "mean_score_pos", "mean_score_neg",
        "tp", "fp", "tn", "fn",
        "precision", "recall", "fpr", "f1", "accuracy", "roc_auc",
    ]
    with open(args.out_metrics, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=fieldnames)
        w.writeheader()
        for r in metrics_rows:
            row = {**r}
            for k in [
                "mean_score_pos", "mean_score_neg",
                "precision", "recall", "fpr", "f1", "accuracy", "roc_auc",
            ]:
                row[k] = f"{r[k]:.4f}" if not np.isnan(r[k]) else ""
            w.writerow(row)
    print(f"wrote: {args.out_metrics}")


if __name__ == "__main__":
    main()
