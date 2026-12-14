import numpy as np
import pandas as pd

from src.core.cec05 import make_cec05
from src.algorithms.aco_r import aco_r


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


def run_aco_safely(oracle, rng, k, m, q, xi):
    try:
        aco_r(oracle, rng, k=k, m=m, q=q, xi=xi)
    except StopIteration:
        pass


def get_best_tuned_params(summary_path="l5_tuning_summary.csv"):
    df_tune = pd.read_csv(summary_path)
    f1_col = [c for c in df_tune.columns if "F1" in c and "med" in c.lower()][0]
    f2_col = [c for c in df_tune.columns if "F2" in c and "med" in c.lower()][0]
    df_tune["rank_sum"] = df_tune[f1_col].rank() + df_tune[f2_col].rank()
    best_row = df_tune.sort_values(["rank_sum", f1_col, f2_col]).iloc[0]

    k = int(best_row["k"])
    m = int(best_row["m"]) if "m" in best_row else 10
    q = float(best_row["q"])
    xi = float(best_row["xi"])
    print(f"Selected tuned parameters from {summary_path}: k={k}, m={m}, q={q}, xi={xi}")
    return k, m, q, xi


def run_tuned_aco_on_test_seeds(k, m, q, xi, out_csv="l5_tuned.csv"):
    dim = 10
    max_fe = 10000 * dim
    func_names = ["F1", "F2", "F3", "F4", "F5"]
    cec_functions, (lo, hi) = make_cec05(dim)
    lb = np.full(dim, float(lo), dtype=float)
    ub = np.full(dim, float(hi), dtype=float)

    rows = []
    for func_name in func_names:
        fn = cec_functions[func_name]
        for seed in range(1, 26):
            oracle = Oracle(fn, lb, ub, max_fe=max_fe)
            rng = np.random.default_rng(seed)
            run_aco_safely(oracle, rng, k=k, m=m, q=q, xi=xi)
            assert oracle.fe == max_fe, f"{func_name} seed {seed}: expected {max_fe} FE, got {oracle.fe}"
            rows.append({
                "alg": "ACO_R_tuned",
                "func": func_name,
                "D": dim,
                "run": seed,
                "error": max(0.0, float(oracle.best_f)),
                "fe": oracle.fe,
            })

    df_tuned = pd.DataFrame(rows, columns=["alg", "func", "D", "run", "error", "fe"])
    df_tuned.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df_tuned)} rows).")
    return df_tuned


def summarize_csv_by_function(df, label):
    func_names = ["F1", "F2", "F3", "F4", "F5"]
    summary = {"Algorithm": label}
    for fn in func_names:
        sub = df[(df["func"] == fn) & (df["D"] == 10)]
        assert len(sub) == 25, f"{label} {fn}: expected 25 runs, found {len(sub)}"
        med = float(np.median(sub["error"]))
        succ = int((sub["error"] < 1e-8).sum())
        summary[fn] = f"{med:.3g} ({succ}/25)"
    return summary


if __name__ == "__main__":
    df_aco_tuned = pd.read_csv("l5_tuned.csv")
    df_aco_default = pd.read_csv("l5_default.csv")

    df_rga = pd.read_csv("src/results/L4_RGA_V1_results.csv")
    df_rga = df_rga[(df_rga["alg"] == "Reference") & (df_rga["D"] == 10)]

    df_de = pd.read_csv("src/results/L4_DE_results.csv")
    df_de = df_de[(df_de["alg"] == "DE/current-to-best/1/bin") & (df_de["D"] == 10)]

    df_sw = pd.read_csv("results/l3_results.csv")
    df_sw = df_sw[(df_sw["alg"] == "SW") & (df_sw["D"] == 10)]

    table_rows = [
        summarize_csv_by_function(df_rga, "RGA (Lab 4 ref.)"),
        summarize_csv_by_function(df_de, "DE/current-to-best/1/bin"),
        summarize_csv_by_function(df_sw, "Solis-Wets (Lab 3)"),
        summarize_csv_by_function(df_aco_default, "ACO_R (default)"),
        summarize_csv_by_function(df_aco_tuned, "ACO_R (tuned)"),
    ]
    df_table = pd.DataFrame(table_rows)
    print("\n=== Comparison Table: Median Error (Successes / 25) ===")
    print(df_table.to_string(index=False))
