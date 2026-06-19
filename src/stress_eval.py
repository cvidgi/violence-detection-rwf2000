import csv
import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import perturbations as P
from .data import load_split, sample_frames
from .metrics import compute_metrics
from .model import ClipClassifier
from .utils import get_device


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"


def main(batch_size: int = 16):
    with open(ROOT / "runs" / EXP / "config.json") as f:
        cfg = json.load(f)
    device = get_device(cfg["train"]["device"])
    H, W = cfg["data"]["image_size"]
    T = cfg["data"]["num_frames"]
    mean = np.array(cfg["data"]["normalize"]["mean"], dtype=np.float32)
    std = np.array(cfg["data"]["normalize"]["std"], dtype=np.float32)

    items = load_split(cfg["data"]["split"], "test")
    root = cfg["data"]["root"]

    print(f"caching frames for {len(items)} clips...")
    t0 = time.time()
    cache = []
    for it in items:
        fr = sample_frames(os.path.join(root, it["path"]), T, (W, H))
        fr = fr.astype(np.float32) / 255.0
        cache.append((it["path"], int(it["label"]), fr))
    print(f"cached in {time.time() - t0:.1f}s")

    model = ClipClassifier(cfg["model"]["name"], cfg["model"]["num_classes"],
                           cfg["model"]["pretrained"]).to(device)
    model.load_state_dict(
        torch.load(ROOT / "runs" / EXP / "model.pt", map_location=device)
    )
    model.eval()

    out_dir = ROOT / "runs" / EXP
    pred_f = open(out_dir / "stress_predictions.csv", "w", newline="")
    pred_w = csv.writer(pred_f)
    pred_w.writerow(["family", "alpha", "path", "label", "pred", "score"])

    metric_rows = []
    with torch.no_grad():
        for fam, spec in P.FAMILIES.items():
            for a in spec["alphas"]:
                # Bind per-(family, alpha) state so the inner loop is uniform.
                if fam == "noise":
                    transform = partial(spec["fn"], rng=np.random.default_rng(42))
                else:
                    transform = spec["fn"]

                ys, ps, ss = [], [], []
                buf_x, buf_paths, buf_y = [], [], []

                t0 = time.time()
                for i, (path, y, fr) in enumerate(cache):
                    x = (transform(fr, a) - mean) / std
                    # cv2/numpy -> torch layout + C-contiguous (required by model.view).
                    x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
                    buf_x.append(torch.from_numpy(x))
                    buf_paths.append(path)
                    buf_y.append(y)

                    if len(buf_x) == batch_size or i == len(cache) - 1:
                        logits = model(torch.stack(buf_x).to(device))
                        prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                        pred = logits.argmax(dim=1).cpu().numpy()
                        for p_, l_, pr_, sc_ in zip(buf_paths, buf_y, pred, prob):
                            ys.append(l_); ps.append(int(pr_)); ss.append(float(sc_))
                            pred_w.writerow(
                                [fam, float(a), p_, l_, int(pr_), f"{float(sc_):.6f}"]
                            )
                        buf_x, buf_paths, buf_y = [], [], []

                # Keep short column names compatible with existing artifacts.
                key_map = {"accuracy": "acc", "precision": "prec",
                           "recall": "rec", "f1": "f1", "roc_auc": "auc"}
                metric_rows.append({
                    "family": fam,
                    "alpha": float(a),
                    "n": len(ys),
                    **{key_map[k]: round(v, 4) for k, v in compute_metrics(ys, ps, ss).items()},
                    "t_sec": round(time.time() - t0, 1),
                })

    pred_f.close()

    with open(out_dir / "stress_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)

    print("wrote:", out_dir / "stress_metrics.csv",
          "and", out_dir / "stress_predictions.csv")


if __name__ == "__main__":
    main()
