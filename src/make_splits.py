import argparse
import json
import os
import random

from .utils import load_config

CLASSES = {"NonFight": 0, "Fight": 1}


def list_clips(root, split_dir):
    items = []
    for cls, label in CLASSES.items():
        cls_dir = os.path.join(root, split_dir, cls)
        for name in sorted(os.listdir(cls_dir)):
            if name.lower().endswith(".avi"):
                items.append({"path": os.path.join(split_dir, cls, name), "label": label})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    root = cfg["data"]["root"]
    seed = cfg["train"]["seed"]
    val_fraction = cfg["data"]["val_fraction"]

    # Author-provided split: train/ and test/. Validation = a slice of train.
    train_all = list_clips(root, "train")
    test = list_clips(root, "test")

    random.Random(seed).shuffle(train_all)
    n_val = int(len(train_all) * val_fraction)
    val = train_all[:n_val]
    train = train_all[n_val:]

    split = {"classes": CLASSES, "root": root, "train": train, "val": val, "test": test}

    out_path = cfg["data"]["split"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(split, f, indent=2)

    print(f"train={len(train)} val={len(val)} test={len(test)} -> {out_path}")


if __name__ == "__main__":
    main()
