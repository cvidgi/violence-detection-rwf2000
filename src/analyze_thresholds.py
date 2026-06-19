import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .metrics import threshold_metrics


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"

# Стоимости ошибок. Пропуск драки (FN) критичнее ложной тревоги (FP)
#  Конкретное соотношение 5:1 фиксируем
# как рабочее предположение и обосновываем в reports/operating_point.md.
C_FN = 5.0
C_FP = 1.0


def load_predictions(path: Path):
    y, s = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            y.append(int(row["label"]))
            s.append(float(row["score"]))
    return np.array(y, dtype=np.int64), np.array(s, dtype=np.float64)


def sweep(y: np.ndarray, s: np.ndarray, taus: np.ndarray):
    """Sweep по tau. Confusion-derived метрики берутся из общего хелпера
    `threshold_metrics`; локально считаем только risk/risk_norm.
    """
    risk_norm_denom = C_FN * int((y == 1).sum()) + C_FP * int((y == 0).sum())

    rows = []
    for tau in taus:
        m = threshold_metrics(y, s, float(tau))
        risk = C_FN * m["fn"] + C_FP * m["fp"]
        rows.append(
            {
                "threshold": float(tau),
                **{k: m[k] for k in [
                    "tp", "fp", "tn", "fn",
                    "precision", "recall", "fpr", "tpr", "f1", "accuracy",
                ]},
                "risk": float(risk),
                "risk_norm": float(risk / risk_norm_denom if risk_norm_denom > 0 else 0.0),
            }
        )
    return rows


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    **r,
                    "precision": f"{r['precision']:.6f}",
                    "recall": f"{r['recall']:.6f}",
                    "fpr": f"{r['fpr']:.6f}",
                    "tpr": f"{r['tpr']:.6f}",
                    "f1": f"{r['f1']:.6f}",
                    "accuracy": f"{r['accuracy']:.6f}",
                    "risk": f"{r['risk']:.4f}",
                    "risk_norm": f"{r['risk_norm']:.6f}",
                    "threshold": f"{r['threshold']:.4f}",
                }
            )


def plot_pr(rows, path: Path):
    rec = np.array([r["recall"] for r in rows])
    pre = np.array([r["precision"] for r in rows])
    order = np.argsort(rec)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot(rec[order], pre[order], "-")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall curve (test, baseline_resnet50)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc(rows, path: Path):
    fpr = np.array([r["fpr"] for r in rows])
    tpr = np.array([r["tpr"] for r in rows])
    order = np.argsort(fpr)
    auc = float(getattr(np, "trapezoid", np.trapz)(tpr[order], fpr[order]))
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot(fpr[order], tpr[order], "-", label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curve (test, baseline_resnet50)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_metrics_vs_threshold(rows, path: Path):
    tau = np.array([r["threshold"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for key, label in [
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "F1"),
        ("accuracy", "accuracy"),
        ("fpr", "FPR"),
    ]:
        ax.plot(tau, np.array([r[key] for r in rows]), "-", label=label)
    ax.axvline(0.5, linestyle="--", label="argmax (tau=0.5)")
    ax.set_xlabel("threshold tau")
    ax.set_ylabel("value")
    ax.set_title("Метрики vs threshold (test, baseline_resnet50)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_risk_vs_threshold(rows, path: Path):
    tau = np.array([r["threshold"] for r in rows])
    risk = np.array([r["risk_norm"] for r in rows])
    i_star = int(np.argmin(risk))
    tau_star = float(tau[i_star])
    r_star = float(risk[i_star])

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(tau, risk, "-",
            label=f"R_norm(tau),  c_FN:c_FP = {int(C_FN)}:{int(C_FP)}")
    ax.axvline(0.5, linestyle="--", label="argmax (tau=0.5)")
    ax.axvline(tau_star, linestyle="-.",
               label=f"tau*={tau_star:.3f},  R_norm={r_star:.3f}")
    ax.set_xlabel("threshold tau")
    ax.set_ylabel("normalised risk R_norm")
    ax.set_title("Risk vs threshold (test, baseline_resnet50)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return tau_star, r_star


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions",
                    default=str(ROOT / "runs" / EXP / "predictions_test.csv"))
    ap.add_argument("--out_csv",
                    default=str(ROOT / "reports" / "threshold_sweep.csv"))
    ap.add_argument("--out_fig_dir",
                    default=str(ROOT / "reports" / "figures"))
    ap.add_argument("--n_grid", type=int, default=1001)
    args = ap.parse_args()

    y, s = load_predictions(Path(args.predictions))
    rows = sweep(y, s, np.linspace(0.0, 1.0, args.n_grid))

    write_csv(rows, Path(args.out_csv))
    fig_dir = Path(args.out_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_pr(rows, fig_dir / "precision_recall_curve.png")
    plot_roc(rows, fig_dir / "roc_curve.png")
    plot_metrics_vs_threshold(rows, fig_dir / "metrics_vs_threshold.png")
    tau_star, r_star = plot_risk_vs_threshold(rows, fig_dir / "risk_vs_threshold.png")

    print(f"wrote: {args.out_csv}, figures -> {fig_dir}")
    print(f"argmin risk: tau*={tau_star:.4f}  R_norm={r_star:.4f}  (c_FN={C_FN}, c_FP={C_FP})")


if __name__ == "__main__":
    main()
