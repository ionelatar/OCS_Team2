import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
FALLBACK_ROOT = r"C:\Users\Simina\Desktop\An1-Master AI\SEM1\OCS\OCS_Team2"

for p in (ROOT, FALLBACK_ROOT, os.path.join(ROOT, "src"), os.path.join(FALLBACK_ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from src.core.cec05 import make_cec05
from src.core.oracle import Oracle
from src.algorithms.aco_r import aco_r
from src.algorithms.rs import solis_wets
from src.algorithms.genetic_algorithms.rga import rga
from src.algorithms.differential_evolution.DE import DE


def trace_to_checkpoints(trace, max_fe, checkpoints):
    """Sample best-so-far trace at checkpoints, padding short traces with last value."""
    arr = np.asarray(trace, dtype=float)
    if arr.size == 0:
        return np.full(len(checkpoints), 1e30, dtype=float)
    best_so_far = np.minimum.accumulate(arr)
    if len(best_so_far) < max_fe:
        pad = np.full(max_fe - len(best_so_far), best_so_far[-1], dtype=float)
        best_so_far = np.concatenate([best_so_far, pad])
    idx = np.clip(np.asarray(checkpoints, dtype=int) - 1, 0, len(best_so_far) - 1)
    return np.maximum(1e-30, best_so_far[idx])


def run_alg(alg_key, oracle, rng, dim):
    try:
        if alg_key == "A1":
            aco_r(oracle, rng, k=50, m=10, q=0.5, xi=0.85)
        elif alg_key == "A2":
            aco_r(oracle, rng, k=20, m=10, q=0.1, xi=0.85)
        elif alg_key == "A3":
            solis_wets(oracle, rng, S=5, F=3)
        elif alg_key == "A4":
            rga(
                oracle,
                rng,
                N=40,
                pc=0.9,
                pm=1.0 / dim,
                alpha=0.5,
                sel="tournament",
                elitism=True,
                sigma=0.1,
                mut="gauss",
                xover="blx",
                b=5.0,
            )
        elif alg_key == "A5":
            DE(oracle, rng, NP=10 * dim, F=0.5, CR=0.9, strategy="current-to-best/1", xover="bin")
    except StopIteration:
        pass


def build_figure(curves, checkpoints, funcs_to_plot, alg_specs, dim, max_fe, out_png, out_pdf):
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, len(funcs_to_plot), figsize=(6.3 * len(funcs_to_plot), 4.6), dpi=200, sharey=False)
    if len(funcs_to_plot) == 1:
        axes = [axes]

    for ax, fn in zip(axes, funcs_to_plot):
        for alg_key, alg_label in alg_specs:
            med, q25, q75 = curves[(fn, alg_key)]
            line, = ax.plot(checkpoints, med, linewidth=1.8, label=alg_label)
            ax.fill_between(checkpoints, q25, q75, color=line.get_color(), alpha=0.16)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, max_fe)
        ax.set_xlabel("Function Evaluations (FE)")
        ax.set_ylabel("Best-so-far error $f(x) - f^*$")
        ax.set_title(f"{fn} ($D = {dim}$, 25 runs)")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    dim = 10
    max_fe = 10000 * dim
    funcs_to_plot = ["F2", "F5"]
    seeds = range(1, 26)
    checkpoints = np.unique(np.geomspace(1, max_fe, num=200).astype(int))

    alg_specs = [
        ("A1", "A1: ACO_R (default)"),
        ("A2", "A2: ACO_R (tuned)"),
        ("A3", "A3: Solis-Wets"),
        ("A4", "A4: RGA (ref.)"),
        ("A5", "A5: DE/current-to-best/1/bin"),
    ]

    cache_path = os.path.join(ROOT, "convergence_traces_cache.npz")
    cached = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    cec_functions, (lo, hi) = make_cec05(dim)
    lb = np.full(dim, float(lo), dtype=float)
    ub = np.full(dim, float(hi), dtype=float)

    t_start = time.perf_counter()
    curves = {}

    for fn in funcs_to_plot:
        f_obj = cec_functions[fn]
        for alg_key, alg_label in alg_specs:
            key = f"{fn}__{alg_key}"
            if f"{key}__med" in cached:
                curves[(fn, alg_key)] = (
                    cached[f"{key}__med"],
                    cached[f"{key}__q25"],
                    cached[f"{key}__q75"],
                )
                print(f"[{fn}] Loaded cached {alg_label}", flush=True)
                continue

            t_alg = time.perf_counter()
            print(f"[{fn}] Running {alg_label}...", flush=True)
            run_curves = []
            for seed in seeds:
                oracle = Oracle(f_obj, lb, ub, max_fe=max_fe)
                rng = np.random.default_rng(seed)
                run_alg(alg_key, oracle, rng, dim=dim)
                run_curves.append(trace_to_checkpoints(oracle.trace, max_fe, checkpoints))

            arr = np.asarray(run_curves, dtype=float)
            med = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)
            curves[(fn, alg_key)] = (med, q25, q75)

            cached[f"{key}__med"] = med
            cached[f"{key}__q25"] = q25
            cached[f"{key}__q75"] = q75
            np.savez(cache_path, **cached)

            print(
                f"[{fn}] Done {alg_label} in {time.perf_counter() - t_alg:.1f}s "
                f"(elapsed: {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

    out_png = os.path.join(ROOT, "fig_task5_convergence_F2_F5.png")
    out_pdf = os.path.join(ROOT, "fig_task5_convergence_F2_F5.pdf")
    build_figure(curves, checkpoints, funcs_to_plot, alg_specs, dim, max_fe, out_png, out_pdf)
    print(f"Saved convergence figure to:\n  {out_png}\n  {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
