import argparse
import csv
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import RWFClipDataset, load_split
from .metrics import compute_metrics
from .model import ClipClassifier
from .utils import get_device, load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["train"]["seed"])
    device = get_device(cfg["train"]["device"])

    items = load_split(cfg["data"]["split"], args.split)
    ds = RWFClipDataset(
        items=items,
        root=cfg["data"]["root"],
        num_frames=cfg["data"]["num_frames"],
        image_size=cfg["data"]["image_size"],
        mean=cfg["data"]["normalize"]["mean"],
        std=cfg["data"]["normalize"]["std"],
    )
    loader = DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )

    model = ClipClassifier(
        cfg["model"]["name"], cfg["model"]["num_classes"], cfg["model"]["pretrained"]
    ).to(device)
    out_dir = os.path.join("runs", cfg["exp_id"])
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location=device))
    model.eval()

    ys, preds, scores = [], [], []
    eval_start = time.time()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            prob = torch.softmax(logits, dim=1)[:, 1]
            ys += y.tolist()
            preds += logits.argmax(dim=1).cpu().tolist()
            scores += prob.cpu().tolist()
    eval_time = time.time() - eval_start

    metrics = compute_metrics(ys, preds, scores)

    # Per-clip predictions (order matches `items` because shuffle=False).
    pred_path = os.path.join(out_dir, f"predictions_{args.split}.csv")
    with open(pred_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "pred", "score"])
        for item, pred, score in zip(items, preds, scores):
            writer.writerow([item["path"], item["label"], pred, f"{score:.6f}"])

    result = {
        "exp_id": cfg["exp_id"],
        "split": args.split,
        "num_samples": len(items),
        "device": str(device),
        "seed": cfg["train"]["seed"],
        "operating_point": cfg["eval"]["operating_point"],
        "eval_time_sec": round(eval_time, 1),
        "metrics": metrics,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print("predictions ->", pred_path)


if __name__ == "__main__":
    main()
