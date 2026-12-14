import csv
import time
import numpy as np
import pandas as pd

from src.core.cec05 import make_cec05
from src.core.oracle import Oracle
from src.algorithms.aco_r import aco_r


def run_aco_with_budget_guard(oracle, rng, k=50, m=10, q=0.5, xi=0.85):
    try:
        aco_r(oracle, rng, k=k, m=m, q=q, xi=xi)
    except StopIteration:
        pass


def build_cec05_bounds_arrays(dim, lower_scalar, upper_scalar):
    """Construiește vectorii de limite inferioare și superioare pentru dimensiunea dim."""
    lower_bounds = np.full(dim, float(lower_scalar), dtype=float)
    upper_bounds = np.full(dim, float(upper_scalar), dtype=float)
    return lower_bounds, upper_bounds


def collect_default_aco_runs_to_csv():
    dim = 10
    max_fe = 10000 * dim  # 100,000 evaluări per rulare
    func_names = ["F1", "F2", "F3", "F4", "F5"]
    f_star = 0.0

    cec_functions, (lo, hi) = make_cec05(dim)
    lower_bounds, upper_bounds = build_cec05_bounds_arrays(dim, lo, hi)

    recorded_runs = []
    start_time = time.time()

    for func_name in func_names:
        objective_fn = cec_functions[func_name]
        seed_errors = []

        for seed in range(1, 26):
            oracle = Oracle(objective_fn, lower_bounds, upper_bounds, max_fe=max_fe)
            rng = np.random.default_rng(seed)

            run_aco_with_budget_guard(oracle, rng, k=50, m=10, q=0.5, xi=0.85)
            assert oracle.fe == max_fe, f"[{func_name} seed={seed}] Expected {max_fe} FE, got {oracle.fe}"

            error = max(0.0, float(oracle.best_f - f_star))
            seed_errors.append(error)

            recorded_runs.append({
                "alg": "aco",
                "func": func_name,
                "D": dim,
                "run": seed,
                "error": error,
                "fe": oracle.fe,
            })

        median_err = float(np.median(seed_errors))
        q25, q75 = np.percentile(seed_errors, [25, 75])
        iqr_err = float(q75 - q25)
        success_count = sum(1 for err in seed_errors if err < 1e-8)
        print(f"{func_name}: median={median_err:.3g}, IQR={iqr_err:.3g}, successes={success_count}/25")

    assert len(recorded_runs) == 125, f"Expected 125 rows, got {len(recorded_runs)}"

    df_runs = pd.DataFrame(recorded_runs, columns=["alg", "func", "D", "run", "error", "fe"])
    df_runs.to_csv("l5_default.csv", index=False)

    with open("l5_default.csv", "r", encoding="utf-8") as csv_file:
        rows_in_file = list(csv.DictReader(csv_file))
        assert len(rows_in_file) == 125
        assert all(int(row["fe"]) == max_fe for row in rows_in_file)

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.2f}s -> saved l5_default.csv (125 rows, 100,000 FE each).")


if __name__ == "__main__":
    class Oracle:
        def __init__(self, f, lb, ub, max_fe):
            self.f, self.lb, self.ub = f, np.asarray(lb, float), np.asarray(ub, float)
            self.max_fe, self.fe = max_fe, 0
            self.best_f, self.trace = np.inf, []
        @property
        def exhausted(self):
            return self.fe >= self.max_fe
        def __call__(self, x):
            if self.exhausted:
                raise StopIteration
            x = np.clip(x, self.lb, self.ub)
            self.fe += 1
            v = float(self.f(x))
            self.best_f = min(self.best_f, v)
            self.trace.append(self.best_f)
            return v
    collect_default_aco_runs_to_csv()