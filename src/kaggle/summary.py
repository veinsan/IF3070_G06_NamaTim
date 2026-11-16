"""Print every logged experiment with its paired fold difference against a reference run.
Run: python -m src.kaggle.summary cls lr_bins10_a1e-3"""
import sys

from src.kaggle.cv import load_results, paired

if __name__ == "__main__":
    task, ref = sys.argv[1], sys.argv[2]
    R = load_results(task)
    sign = 1 if task == "cls" else -1
    rows = sorted(R.values(), key=lambda r: -sign * r["cv"])
    print(f"{'name':38s} {'cv':>8s} {'std':>7s} {'gap':>8s} {'d_vs_ref':>9s} {'2se':>7s} sig")
    for r in rows:
        d, se = paired(R[ref], r)
        sig = "*" if sign * d > se else ("-" if sign * d < -se else "")
        print(f"{r['name']:38s} {r['cv']:8.5f} {r['std']:7.5f} {r['gap']:+8.5f} {d:+9.5f} {se:7.5f} {sig}")
