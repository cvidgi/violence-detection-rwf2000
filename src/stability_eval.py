import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_split, sample_frames
from .model import ClipClassifier
from .utils import get_device


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"


def forward_gradful(model: ClipClassifier, x: torch.Tensor) -> torch.Tensor:
    """Forward без `torch.no_grad` в backbone, чтобы можно было брать
    градиент по входу. Возвращает logits [B, 2]."""
    b, t, c, h, w = x.shape
    feats = model.backbone(x.view(b * t, c, h, w))
    feats = feats.view(b, t, -1).mean(dim=1)
    return model.head(feats)


def margin_fn(logits: torch.Tensor) -> torch.Tensor:
    """m = logit[Fight] - logit[NonFight]. Знак margin = предсказанный класс."""
    return logits[:, 1] - logits[:, 0]


def fgsm_flip_epsilon(model, x_pix, mean, std, eps_max=0.10, n_bisect=14):
    """Бисекция: минимальное eps in [0, eps_max], при котором FGSM-шаг по знаку
    градиента margin меняет знак margin.

    Работаем в "пиксельном" пространстве [0, 1] (до нормализации), это даёт
    интерпретируемый eps. После шага клипим в [0, 1] и заново нормализуем
    перед прогоном через модель.
    """
    x_pix = x_pix.detach()

    def margin_at(eps, direction):
        x_adv = torch.clamp(x_pix + eps * direction, 0.0, 1.0)
        x_norm = (x_adv - mean) / std
        with torch.no_grad():
            m = margin_fn(forward_gradful(model, x_norm)).item()
        return m

    x_norm = ((x_pix - mean) / std).detach().requires_grad_(True)
    m0 = margin_fn(forward_gradful(model, x_norm))
    m0_val = float(m0.item())
    m0.backward()
    # Градиент в пиксельном пространстве: dm/dx_pix = (dm/dx_norm)/std.
    g_pix = x_norm.grad / std
    # Хотим уменьшить |margin| -> двигаем x_pix в направлении -sign(m) * sign(g_pix).
    direction = -np.sign(m0_val) * torch.sign(g_pix).detach()

    grad_inf = float(g_pix.detach().abs().max().item())
    grad_l2 = float(g_pix.detach().pow(2).sum().sqrt().item())

    if np.sign(margin_at(eps_max, direction)) == np.sign(m0_val):
        return {"margin": m0_val, "grad_inf": grad_inf, "grad_l2": grad_l2,
                "eps_min": None, "flipped": False}

    l, r = 0.0, eps_max
    for _ in range(n_bisect):
        mid = 0.5 * (l + r)
        m_mid = margin_at(mid, direction)
        if np.sign(m_mid) == np.sign(m0_val):
            l = mid
        else:
            r = mid
    return {"margin": m0_val, "grad_inf": grad_inf, "grad_l2": grad_l2,
            "eps_min": r, "flipped": True}


def main(n_subset: int = 80, eps_max: float = 0.10, seed: int = 42):
    with open(ROOT / "runs" / EXP / "config.json") as f:
        cfg = json.load(f)
    device = get_device(cfg["train"]["device"])
    H, W = cfg["data"]["image_size"]
    T = cfg["data"]["num_frames"]
    mean = torch.tensor(cfg["data"]["normalize"]["mean"], dtype=torch.float32,
                        device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(cfg["data"]["normalize"]["std"], dtype=torch.float32,
                       device=device).view(1, 1, 3, 1, 1)

    items_all = load_split(cfg["data"]["split"], "test")
    random.Random(seed).shuffle(items_all)
    # стратифицированный подсэмпл: 40 + 40
    fights = [it for it in items_all if it["label"] == 1][:n_subset // 2]
    nofight = [it for it in items_all if it["label"] == 0][:n_subset // 2]
    items = fights + nofight
    print(f"subset: {len(items)} (Fight={len(fights)} NonFight={len(nofight)})")

    model = ClipClassifier(cfg["model"]["name"], cfg["model"]["num_classes"],
                           cfg["model"]["pretrained"]).to(device)
    model.load_state_dict(
        torch.load(ROOT / "runs" / EXP / "model.pt", map_location=device))
    model.eval()

    rows = []
    root = cfg["data"]["root"]
    t0 = time.time()
    for it in items:
        fr = sample_frames(os.path.join(root, it["path"]), T, (W, H))
        fr = fr.astype(np.float32) / 255.0
        x_pix = torch.from_numpy(fr.transpose(0, 3, 1, 2)) \
                     .unsqueeze(0).contiguous().to(device)
        res = fgsm_flip_epsilon(model, x_pix, mean, std, eps_max=eps_max)
        rows.append({"path": it["path"], "label": it["label"], **res})

    out_path = ROOT / "runs" / EXP / "stability.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote: {out_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
