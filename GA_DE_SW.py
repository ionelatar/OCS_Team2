import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon

from core.oracle import Oracle
from core.cec05 import make_cec05
from src.algorithms.genetic_algorithms.rga import rga
from algorithms.differential_evolution.DE import DE
from src.algorithms.rs import solis_wets


def pad_trace(trace, max_fe):
    arr = np.asarray(trace, dtype=float)
    if len(arr) >= max_fe:
        return arr[:max_fe]
    if len(arr) == 0:
        return np.full(max_fe, np.nan)
    return np.pad(arr, (0, max_fe - len(arr)), mode="edge")


def run_all_methods(funcs, lo, hi, D=10, max_fe=10000, seeds=range(1, 26)):
    methods = {
        "RGA (reference)": lambda o, rng: rga(o, rng),
        "DE/rand/1/bin": lambda o, rng: DE(o, rng, NP=10 * D, F=0.5, CR=0.9, strategy="rand/1", xover="bin"),
        "DE/current-to-best/1/bin": lambda o, rng: DE(o, rng, NP=10 * D, F=0.5, CR=0.9, strategy="current-to-best/1", xover="bin"),
        "Solis-Wets": lambda o, rng: solis_wets(o, rng),
    }

    rows = []
    traces = {m: {fname: [] for fname in funcs} for m in methods}

    for m_name, m_fn in methods.items():
        for fname, f in funcs.items():
            for s in seeds:
                o = Oracle(f, [lo] * D, [hi] * D, max_fe=max_fe)
                rng = np.random.default_rng(s)
                m_fn(o, rng)

                rows.append({
                    "alg": m_name,
                    "func": fname,
                    "D": D,
                    "run": s,
                    "error": o.best_f,
                    "fe": o.fe,
                })
                traces[m_name][fname].append(pad_trace(o.trace, max_fe))

    df = pd.DataFrame(rows)
    df.to_csv("L4_task6_results.csv", index=False)
    print("Saved L4_task6_results.csv")
    return df, traces, list(methods.keys())


def make_convergence_plot(traces, method_names, max_fe=10000, out_path="figure1.png"):
    colors = {
        "RGA (reference)": "#c85a17",
        "DE/rand/1/bin": "#1f4e78",
        "DE/current-to-best/1/bin": "#2e7d32",
        "Solis-Wets": "#6e6e6e",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(1, max_fe + 1)

    for ax, fname in zip(axes, ["F2", "F5"]):
        for m in method_names:
            arr = np.vstack(traces[m][fname])
            med = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)

            ax.plot(x, med, label=m, color=colors[m], linewidth=2)
            ax.fill_between(x, q25, q75, color=colors[m], alpha=0.18)

        ax.set_yscale("log")
        ax.set_xlim(0, max_fe)
        ax.set_xlabel("function evaluations")
        ax.set_title(f"{fname}, D = 10, 25 runs")
        ax.grid(True, which="major", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("best-so-far error")
    axes[0].legend(loc="lower left", frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"Saved {out_path}")


def stats_comparison(df, method_names, func_names):
    med_df = df.pivot_table(index="func", columns="alg", values="error", aggfunc="median").reindex(
        index=func_names, columns=method_names
    )
    print("\n=== Medians (F1..F5) ===")
    print(med_df.to_string(float_format=lambda x: f"{x:.3e}"))

    ranks = med_df.rank(axis=1, ascending=True)
    avg_ranks = ranks.mean(axis=0).sort_values()
    print("\n=== Average ranks ===")
    for alg, r in avg_ranks.items():
        print(f"{alg:25s}: {r:.2f}")

    stat, p_friedman = friedmanchisquare(*[med_df[m].values for m in method_names])
    print(f"\nFriedman: chi2 = {stat:.4f}, p = {p_friedman:.4f}")

    print("\n=== Wilcoxon DE/rand/1/bin vs RGA (reference) per function ===")
    for fname in func_names:
        v1 = df[(df["func"] == fname) & (df["alg"] == "DE/rand/1/bin")].sort_values("run")["error"].values
        v2 = df[(df["func"] == fname) & (df["alg"] == "RGA (reference)")].sort_values("run")["error"].values
        w_stat, p_val = wilcoxon(v1, v2)
        diff_med = np.median(v1 - v2)
        print(f"{fname}: W = {w_stat:.1f}, p = {p_val:.3e}, median_diff = {diff_med:.3e}")

    best_alg = avg_ranks.index[0]
    others = [m for m in method_names if m != best_alg]
    p_vals = []
    info = []

    best_vals = df[df["alg"] == best_alg].sort_values(["func", "run"])["error"].values
    for m in others:
        m_vals = df[df["alg"] == m].sort_values(["func", "run"])["error"].values
        _, p = wilcoxon(best_vals, m_vals)
        p_vals.append(p)
        info.append((m, avg_ranks[m], p, np.median(best_vals - m_vals)))

    order = np.argsort(p_vals)
    holm = np.zeros(len(p_vals))
    k = len(p_vals)
    for pos, idx in enumerate(order):
        val = p_vals[idx] * (k - pos)
        holm[idx] = min(1.0, max(val, holm[order[pos - 1]] if pos > 0 else 0.0))

    print(f"\n=== vs best ({best_alg}) across all paired runs ===")
    for i, (m, r, p, d) in enumerate(info):
        print(f"{m:25s} | rank={r:.2f} | p={p:.3e} | holm_p={holm[i]:.3e} | med_diff={d:.3e}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    D = 10
    MAX_FE = 10000
    SEEDS = range(1, 26)

    funcs, (lo, hi) = make_cec05(D)
    df, traces, m_names = run_all_methods(funcs, lo, hi, D=D, max_fe=MAX_FE, seeds=SEEDS)
    make_convergence_plot(traces, m_names, max_fe=MAX_FE, out_path="figure1.png")
    stats_comparison(df, m_names, list(funcs.keys()))

    print(f"\nElapsed: {time.perf_counter() - t0:.2f} s")