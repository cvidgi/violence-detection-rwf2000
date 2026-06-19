import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"


def load_predictions(path: Path):
    y, s = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            y.append(int(r["label"]))
            s.append(float(r["score"]))
    return np.array(y, dtype=np.int64), np.array(s, dtype=np.float64)


def reliability_bins(y, s, n_bins: int):
    """Возвращает массивы по бинам: lo, hi, count, mean_conf, frac_pos.
    Бины - равной ширины в [0, 1], последний включает правую границу.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum(np.searchsorted(edges, s, side="right") - 1, n_bins - 1)
    idx = np.clip(idx, 0, n_bins - 1)

    lo, hi = edges[:-1], edges[1:]
    count = np.zeros(n_bins, dtype=np.int64)
    mean_conf = np.full(n_bins, np.nan, dtype=np.float64)
    frac_pos = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        m = idx == b
        c = int(m.sum())
        count[b] = c
        if c > 0:
            mean_conf[b] = float(s[m].mean())
            frac_pos[b] = float(y[m].mean())
    return lo, hi, count, mean_conf, frac_pos


def plot_reliability(lo, hi, count, mean_conf, frac_pos, out_path: Path):
    centers = 0.5 * (lo + hi)
    width = (hi - lo) * 0.9

    fig, (ax1, ax2) = plt.subplots(
        nrows=2, ncols=1, figsize=(5.6, 6.0),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )
    ax1.plot([0, 1], [0, 1], "--", label="идеальная калибровка")
    mask = count > 0
    ax1.bar(centers[mask], frac_pos[mask], width=width[mask],
            edgecolor="black", alpha=0.6,
            label="фактическая доля Fight в бине")
    ax1.scatter(centers[mask], mean_conf[mask], marker="o",
                label="средний score в бине")
    ax1.set_ylabel("frac(Fight) / mean(score)")
    ax1.set_ylim(0, 1.02)
    ax1.set_xlim(0, 1)
    ax1.set_title("Reliability diagram (test, baseline_resnet50)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.bar(centers, count, width=width, edgecolor="black", alpha=0.6)
    ax2.set_xlabel("score")
    ax2.set_ylabel("count")
    ax2.set_xlim(0, 1)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions",
        default=str(ROOT / "runs" / EXP / "predictions_test.csv"),
    )
    ap.add_argument(
        "--out_json", default=str(ROOT / "reports" / "calibration.json")
    )
    ap.add_argument(
        "--out_fig",
        default=str(ROOT / "reports" / "figures" / "reliability_diagram.png"),
    )
    ap.add_argument("--n_bins", type=int, default=10)
    args = ap.parse_args()

    y, s = load_predictions(Path(args.predictions))
    n = int(len(y))

    lo, hi, count, mean_conf, frac_pos = reliability_bins(y, s, args.n_bins)

    # ECE - взвешенная по населённости бина |frac_pos - mean_conf|.
    gaps = np.where(count > 0, np.abs(frac_pos - mean_conf), 0.0)
    ece = float((np.where(count > 0, count / max(1, n), 0.0) * gaps).sum())
    # MCE - максимальный gap по непустым бинам.
    mce = float(gaps[count > 0].max()) if (count > 0).any() else float("nan")
    mean_conf_overall = float(s.mean()) if n > 0 else float("nan")
    actual_pos = float(y.mean()) if n > 0 else float("nan")

    out = {
        "n": n,
        "n_bins": int(args.n_bins),
        "ece": ece,
        "mce": mce,
        "mean_confidence": mean_conf_overall,
        "actual_positive_rate": actual_pos,
        "bins": [
            {
                "bin_lo": float(lo[i]),
                "bin_hi": float(hi[i]),
                "count": int(count[i]),
                "mean_confidence": (
                    float(mean_conf[i]) if count[i] > 0 else None
                ),
                "frac_positive": (
                    float(frac_pos[i]) if count[i] > 0 else None
                ),
            }
            for i in range(args.n_bins)
        ],
    }

    plot_reliability(lo, hi, count, mean_conf, frac_pos, Path(args.out_fig))
    print(f"figure -> {args.out_fig}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote: {args.out_json}")

    print(
        f"n={n}  bins={args.n_bins}  ECE={ece:.4f}  MCE={mce:.4f}  "
        f"mean conf={mean_conf_overall:.4f}  actual+={actual_pos:.4f}"
    )


if __name__ == "__main__":
    main()
