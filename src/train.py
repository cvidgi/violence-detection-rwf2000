import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import RWFClipDataset, load_split
from .metrics import compute_metrics
from .model import ClipClassifier
from .utils import get_device, load_config, set_seed


def make_loader(items, cfg, shuffle):
    ds = RWFClipDataset(
        items=items,
        root=cfg["data"]["root"],
        num_frames=cfg["data"]["num_frames"],
        image_size=cfg["data"]["image_size"],
        mean=cfg["data"]["normalize"]["mean"],
        std=cfg["data"]["normalize"]["std"],
    )
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["train"]["num_workers"],
    )


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion):
    model.eval()
    ys, preds, scores = [], [], []
    running = 0.0
    for x, y in loader:
        y = y.to(device)
        logits = model(x.to(device))
        running += criterion(logits, y).item() * y.size(0)
        prob = torch.softmax(logits, dim=1)[:, 1]
        ys += y.cpu().tolist()
        preds += logits.argmax(dim=1).cpu().tolist()
        scores += prob.cpu().tolist()
    metrics = compute_metrics(ys, preds, scores)
    metrics["loss"] = running / len(loader.dataset)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["train"]["seed"])
    device = get_device(cfg["train"]["device"])
    print("device:", device)

    train_loader = make_loader(load_split(cfg["data"]["split"], "train"), cfg, shuffle=True)
    val_loader = make_loader(load_split(cfg["data"]["split"], "val"), cfg, shuffle=False)

    model = ClipClassifier(
        cfg["model"]["name"], cfg["model"]["num_classes"], cfg["model"]["pretrained"]
    ).to(device)
    optimizer = torch.optim.Adam(
        model.head.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    total_start = time.time()
    for epoch in range(cfg["train"]["epochs"]):
        epoch_start = time.time()
        model.eval()  # backbone is a frozen feature extractor; only the head learns
        running = 0.0
        correct = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
        train_loss = running / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        val = evaluate_loader(model, val_loader, device, criterion)
        epoch_time = time.time() - epoch_start
        print(
            f"epoch {epoch + 1}/{cfg['train']['epochs']} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.3f} "
            f"val_f1={val['f1']:.3f} val_auc={val['roc_auc']:.3f} "
            f"time={epoch_time:.1f}s"
        )

    print(f"total training time: {time.time() - total_start:.1f}s")
    out_dir = os.path.join("runs", cfg["exp_id"])
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
