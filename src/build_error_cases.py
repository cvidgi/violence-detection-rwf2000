import argparse
import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP = "baseline_resnet50"


def load_predictions(path: Path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "path": r["path"],
                    "label": int(r["label"]),
                    "score": float(r["score"]),
                }
            )
    return rows


def select_buckets(rows, tau: float, k: int):
    """Возвращает 4 списка с правилами:
    - FP: label=0, score>=tau, отсортированы по score down (самые уверенные ложные).
    - FN: label=1, score<tau, отсортированы по score up (самые уверенные пропуски).
    - TP_border: label=1, score>=tau, отсортированы по score up (впритык).
    - TN_border: label=0, score<tau, отсортированы по score down (впритык).
    Каждый обрезается до k.
    """
    fp = sorted(
        [r for r in rows if r["label"] == 0 and r["score"] >= tau],
        key=lambda r: -r["score"],
    )[:k]
    fn = sorted(
        [r for r in rows if r["label"] == 1 and r["score"] < tau],
        key=lambda r: r["score"],
    )[:k]
    tp = sorted(
        [r for r in rows if r["label"] == 1 and r["score"] >= tau],
        key=lambda r: r["score"],
    )[:k]
    tn = sorted(
        [r for r in rows if r["label"] == 0 and r["score"] < tau],
        key=lambda r: -r["score"],
    )[:k]
    return {
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "true_negative": tn,
    }


def write_bucket(name: str, items, data_root: Path, out_root: Path, copy: bool):
    out_dir = out_root / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for rank, r in enumerate(items, start=1):
        src = data_root / r["path"]
        orig = Path(r["path"]).name
        score_str = f"{r['score']:.4f}".replace("0.", "0p")
        new_name = f"{rank:02d}__s{score_str}__{orig}"
        dst = out_dir / new_name
        if copy:
            if not src.exists():
                print(f"  [warn] missing source: {src}")
                continue
            shutil.copy2(src, dst)
        manifest.append(
            {
                "rank": rank,
                "score": r["score"],
                "label": r["label"],
                "src_path": r["path"],
                "file": new_name,
            }
        )
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["rank", "score", "label", "src_path", "file"]
        )
        w.writeheader()
        for m in manifest:
            w.writerow({**m, "score": f"{m['score']:.6f}"})
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions",
        default=str(ROOT / "runs" / EXP / "predictions_test.csv"),
    )
    ap.add_argument("--data_root", default=str(ROOT / "data" / "RWF-2000"))
    ap.add_argument(
        "--out_root", default=str(ROOT / "reports" / "error_cases")
    )
    ap.add_argument("--tau", type=float, default=0.081)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no_copy", action="store_true",
                    help="не копировать .avi, только манифесты (для отладки)")
    args = ap.parse_args()

    rows = load_predictions(Path(args.predictions))
    buckets = select_buckets(rows, tau=args.tau, k=args.k)
    out_root = Path(args.out_root)
    data_root = Path(args.data_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"tau={args.tau}, top-{args.k} per bucket")
    for name, items in buckets.items():
        manifest = write_bucket(
            name, items, data_root, out_root, copy=not args.no_copy
        )
        print(f"  {name}: {len(manifest)} clips -> {out_root / name}")


if __name__ == "__main__":
    main()
