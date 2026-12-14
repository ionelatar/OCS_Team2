import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
FALLBACK_ROOT = r"C:\Users\Simina\Desktop\An1-Master AI\SEM1\OCS\OCS_Team2"

for p in (ROOT, FALLBACK_ROOT, os.path.join(ROOT, "src"), os.path.join(FALLBACK_ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

FUNCTIONS = ["F1", "F2", "F3", "F4", "F5"]
DIM = 10


def resolve_path(rel_path):
    """Resolve a path relative to project root or fallback root."""
    for base in (ROOT, FALLBACK_ROOT, "."):
        candidate = os.path.join(base, rel_path)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find file: {rel_path}")


def holm_adjust(p_dict):
    """Apply Holm step-down correction to a mapping of {label: raw_p_value}."""
    labels = list(p_dict.keys())
    raw = np.array([p_dict[lbl] for lbl in labels], dtype=float)
    m = len(raw)
    order = np.argsort(raw)

    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        scaled = (m - rank_idx) * raw[orig_idx]
        running_max = max(running_max, min(1.0, scaled))
        adj_sorted[orig_idx] = running_max

    return {labels[i]: float(adj_sorted[i]) for i in range(m)}


def load_algorithm_runs():
    """Load D=10, F1..F5 runs (run 1..25) for all five algorithms."""
    df_default = pd.read_csv(resolve_path("l5_default.csv"))
    df_default = df_default[(df_default["func"].isin(FUNCTIONS)) & (df_default["D"] == DIM)].copy()
    df_default["algo_label"] = "A1: ACO_R (default)"

    df_tuned = pd.read_csv(resolve_path("l5_tuned.csv"))
    df_tuned = df_tuned[(df_tuned["func"].isin(FUNCTIONS)) & (df_tuned["D"] == DIM)].copy()
    df_tuned["algo_label"] = "A2: ACO_R (tuned)"

    df_sw = pd.read_csv(resolve_path(os.path.join("results", "l3_results.csv")))
    df_sw = df_sw[(df_sw["alg"] == "SW") & (df_sw["func"].isin(FUNCTIONS)) & (df_sw["D"] == DIM)].copy()
    df_sw["algo_label"] = "A3: Solis-Wets"

    df_rga = pd.read_csv(resolve_path(os.path.join("src", "results", "L4_RGA_V1_results.csv")))
    df_rga = df_rga[(df_rga["alg"] == "Reference") & (df_rga["func"].isin(FUNCTIONS)) & (df_rga["D"] == DIM)].copy()
    df_rga["algo_label"] = "A4: RGA (ref.)"

    df_de = pd.read_csv(resolve_path(os.path.join("src", "results", "L4_DE_results.csv")))
    df_de = df_de[
        (df_de["alg"] == "DE/current-to-best/1/bin")
        & (df_de["func"].isin(FUNCTIONS))
        & (df_de["D"] == DIM)
    ].copy()
    df_de["algo_label"] = "A5: DE/current-to-best/1/bin"

    all_df = pd.concat([df_default, df_tuned, df_sw, df_rga, df_de], ignore_index=True)
    all_df["run"] = all_df["run"].astype(int)
    all_df["error"] = all_df["error"].astype(float)
    return all_df


def main():
    df = load_algorithm_runs()
    algo_order = [
        "A1: ACO_R (default)",
        "A2: ACO_R (tuned)",
        "A3: Solis-Wets",
        "A4: RGA (ref.)",
        "A5: DE/current-to-best/1/bin",
    ]

    # Verify 25 runs per algorithm and function
    for algo in algo_order:
        for fn in FUNCTIONS:
            cnt = len(df[(df["algo_label"] == algo) & (df["func"] == fn)])
            if cnt != 25:
                print(f"Warning: {algo} on {fn} has {cnt} rows (expected 25).")

    # 1. Per-function median error and rank (1 = lowest median error)
    med_table = (
        df.groupby(["func", "algo_label"])["error"]
        .median()
        .unstack("algo_label")
        .reindex(index=FUNCTIONS, columns=algo_order)
    )
    print("\n=== Per-function median error (D=10) ===")
    print(med_table.to_string())

    ranks_per_func = med_table.rank(axis=1, method="average", ascending=True)
    avg_ranks = ranks_per_func.mean(axis=0)
    print("\n=== Average rank across F1..F5 (1 = best) ===")
    print(avg_ranks.sort_values().to_string())

    # 2. Friedman test across the 5 functions (treatments = algorithms, blocks = functions)
    chi2_stat, friedman_p = stats.friedmanchisquare(
        *[med_table[col].to_numpy(dtype=float) for col in algo_order]
    )
    print(f"\n=== Friedman test ===\nchi2 = {chi2_stat:.6g}, p-value = {friedman_p:.6g}")

    # 3. Post-hoc pairwise Wilcoxon signed-rank tests vs best-ranked algorithm + Holm adjustment
    best_algo = avg_ranks.idxmin()
    print(f"\nBest-ranked algorithm overall: {best_algo}")

    piv_runs = df.pivot_table(index=["func", "run"], columns="algo_label", values="error", aggfunc="first")
    piv_runs = piv_runs[algo_order].dropna()

    raw_wilcoxon_p = {}
    effect_sizes = {}
    for col in algo_order:
        if col == best_algo:
            continue
        x_best = piv_runs[best_algo].to_numpy(dtype=float)
        x_other = piv_runs[col].to_numpy(dtype=float)
        # Negative median(x_best - x_other) means best_algo has lower error than col
        diff = x_best - x_other
        stat_w, p_val = stats.wilcoxon(x_best, x_other, alternative="two-sided", zero_method="wilcox")
        raw_wilcoxon_p[col] = float(p_val)
        effect_sizes[col] = float(np.median(diff))

    holm_p = holm_adjust(raw_wilcoxon_p)

    rows_out = []
    for col in algo_order:
        if col == best_algo:
            rows_out.append({
                "Algorithm": col,
                "Average rank": round(float(avg_ranks[col]), 3),
                "Wilcoxon p vs best": "(best)",
                "Holm-adjusted p": "(best)",
                "Effect size median(best - other)": 0.0,
            })
        else:
            rows_out.append({
                "Algorithm": col,
                "Average rank": round(float(avg_ranks[col]), 3),
                "Wilcoxon p vs best": f"{raw_wilcoxon_p[col]:.4e}",
                "Holm-adjusted p": f"{holm_p[col]:.4e}",
                "Effect size median(best - other)": f"{effect_sizes[col]:.4e}",
            })

    df_stats_out = pd.DataFrame(rows_out)
    out_csv = os.path.join(ROOT, "l5_stats_summary.csv")
    df_stats_out.to_csv(out_csv, index=False)

    print("\n=== Table 6 draft (4.5 Statistical comparison) ===")
    print(df_stats_out.to_string(index=False))
    print(f"\nSaved summary to: {out_csv}")


if __name__ == "__main__":
    main()
