import os
import sys
import time
import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
FALLBACK_ROOT = r"C:\Users\Simina\Desktop\An1-Master AI\SEM1\OCS\OCS_Team2"

for p in (ROOT, FALLBACK_ROOT, os.path.join(ROOT, "src"), os.path.join(FALLBACK_ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from src.core.oracle import Oracle
from src.core.cec05 import make_cec05
from src.algorithms.aco_r import aco_r



def main():
    t0 = time.perf_counter()
    D = 10
    MAX_FE = 100_000
    TUNING_SEEDS = range(26, 36)
    GRID = [(q, xi, k) for q in (0.1, 0.5) for xi in (0.5, 0.85) for k in (20, 50)]

    funcs, (lo, hi) = make_cec05(D)
    rows = []
    total_runs = len(GRID) * 2 * len(list(TUNING_SEEDS))
    done = 0

    for q, xi, k in GRID:
        for fname in ("F1", "F2"):
            for seed in TUNING_SEEDS:
                o = Oracle(funcs[fname], [lo] * D, [hi] * D, max_fe=MAX_FE)
                rng = np.random.default_rng(seed)
                try:
                    aco_r(o, rng, k=k, m=10, q=q, xi=xi)
                except StopIteration:
                    pass
                rows.append({
                    "q": q, "xi": xi, "k": k,
                    "func": fname, "seed": seed,
                    "error": float(o.best_f), "fe": int(o.fe),
                })
                done += 1
                if done % 5 == 0 or done == total_runs:
                    print(f"[{done}/{total_runs}] q={q}, xi={xi}, k={k}, {fname}, seed={seed} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(os.path.join(ROOT, "l5_tuning_raw.csv"), index=False)

    summary = []
    for q, xi, k in GRID:
        f1 = df_raw[(df_raw.q == q) & (df_raw.xi == xi) & (df_raw.k == k) & (df_raw.func == "F1")]["error"]
        f2 = df_raw[(df_raw.q == q) & (df_raw.xi == xi) & (df_raw.k == k) & (df_raw.func == "F2")]["error"]
        summary.append({
            "q": q, "xi": xi, "k": k,
            "F1_med": float(f1.median()), "F1_IQR": float(f1.quantile(0.75) - f1.quantile(0.25)),
            "F2_med": float(f2.median()), "F2_IQR": float(f2.quantile(0.75) - f2.quantile(0.25)),
        })

    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(os.path.join(ROOT, "l5_tuning_summary.csv"), index=False)

    print(f"\nDone in {time.perf_counter() - t0:.2f}s | Total FE: {int(df_raw['fe'].sum())}")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.3e}" if 0 < abs(x) < 1e-2 or abs(x) > 1e3 else f"{x:.2f}"))


if __name__ == "__main__":
    main()
