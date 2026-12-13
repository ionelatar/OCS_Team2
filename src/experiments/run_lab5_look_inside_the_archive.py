import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
FALLBACK_ROOT = r"C:\Users\Simina\Desktop\An1-Master AI\SEM1\OCS\OCS_Team2"

for p in (ROOT, FALLBACK_ROOT, os.path.join(ROOT, "src"), os.path.join(FALLBACK_ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from src.core.oracle import Oracle
from src.core.cec05 import make_cec05


def _eval_one(oracle, x):
    """Evaluate a single candidate vector across common Oracle interfaces."""
    x_arr = np.asarray(x, dtype=float)
    for attr in ("evaluate", "eval_one", "call", "__call__"):
        if attr == "__call__" and callable(oracle):
            return float(oracle(x_arr))
        fn = getattr(oracle, attr, None)
        if callable(fn):
            return float(fn(x_arr))
    raise AttributeError("Could not find a callable evaluation method on Oracle.")


def _get_fe(oracle, fallback):
    """Read current function evaluation count from Oracle."""
    for attr in ("fe", "nfe", "evals", "evaluations", "_fe", "_nfe"):
        val = getattr(oracle, attr, None)
        if isinstance(val, (int, np.integer)):
            return int(val)
    return int(fallback)


def _get_max_fe(oracle, default_max_fe):
    """Read budget limit from Oracle."""
    for attr in ("max_fe", "budget", "max_evals", "_max_fe"):
        val = getattr(oracle, attr, None)
        if isinstance(val, (int, np.integer)):
            return int(val)
    return int(default_max_fe)


def _get_best_err(oracle, current_best):
    """Read best-so-far error/fitness from Oracle."""
    for attr in ("best_f", "best_error", "best_val", "best", "_best_f"):
        val = getattr(oracle, attr, None)
        if isinstance(val, (int, float, np.floating)):
            return float(val)
    return float(current_best)


def run_traced_acor(oracle, rng, lo_vec, hi_vec, max_fe=100_000, k=20, m=10, q=0.1, xi=0.85, width_floor=1e-12):
    """Run ACO_R with the tuned configuration and record (fe, mean_sigma, best_error)."""
    lo = np.asarray(lo_vec, dtype=float)
    hi = np.asarray(hi_vec, dtype=float)
    D = len(lo)
    budget = _get_max_fe(oracle, max_fe)
    fe_count = 0
    best_so_far = np.inf

    # Initialize the archive with k uniform solutions
    X = rng.uniform(lo, hi, size=(k, D))
    f = np.empty(k, dtype=float)
    for i in range(k):
        f[i] = _eval_one(oracle, X[i])
        fe_count += 1
        if f[i] < best_so_far:
            best_so_far = f[i]

    # Sort archive solutions from best to worst
    idx = np.argsort(f)
    X, f = X[idx], f[idx]

    # Compute fixed rank-based weights and selection probabilities
    ranks = np.arange(k, dtype=float)
    w = np.exp(-(ranks ** 2) / (2.0 * (q * k) ** 2)) / (q * k * np.sqrt(2.0 * np.pi))
    p = w / np.sum(w)

    trace = []

    while _get_fe(oracle, fe_count) < budget:
        # Compute sigma matrix (k x D): average absolute coordinate distance to archive members
        diff = np.abs(X[:, None, :] - X[None, :, :])
        sigma_mat = xi * np.sum(diff, axis=1) / max(k - 1, 1)
        sigma_mat = np.maximum(sigma_mat, width_floor)

        # Sample m guide indices and compute mean chosen width for this step
        guides = rng.choice(k, size=m, p=p)
        chosen_sigmas = sigma_mat[guides]
        mean_sigma_step = float(np.mean(chosen_sigmas))

        # Sample m candidate solutions around selected guides and clamp to domain bounds
        Z = rng.normal(loc=X[guides], scale=chosen_sigmas)
        Z = np.clip(Z, lo, hi)

        f_new = np.empty(m, dtype=float)
        evaluated = 0
        try:
            for a in range(m):
                if _get_fe(oracle, fe_count) >= budget:
                    break
                val = _eval_one(oracle, Z[a])
                f_new[a] = val
                fe_count += 1
                if val < best_so_far:
                    best_so_far = val
                evaluated += 1
        except StopIteration:
            pass

        # Merge evaluated solutions with the archive and keep the top k
        if evaluated > 0:
            X_all = np.vstack([X, Z[:evaluated]])
            f_all = np.concatenate([f, f_new[:evaluated]])
            order = np.argsort(f_all)[:k]
            X, f = X_all[order], f_all[order]

        cur_fe = _get_fe(oracle, fe_count)
        cur_best = _get_best_err(oracle, best_so_far)
        trace.append({
            "fe": cur_fe,
            "mean_sigma": mean_sigma_step,
            "best_error": cur_best,
        })

        if cur_fe >= budget:
            break

    return pd.DataFrame(trace)


def main():
    D = 10
    MAX_FE = 100_000
    SEED = 1
    K, M, Q, XI = 20, 10, 0.1, 0.85

    funcs, (lo, hi) = make_cec05(D)
    lo_vec = np.full(D, lo, dtype=float)
    hi_vec = np.full(D, hi, dtype=float)
    traces = {}

    for fname in ("F2", "F5"):
        o = Oracle(funcs[fname], lo_vec, hi_vec, max_fe=MAX_FE)
        rng = np.random.default_rng(SEED)
        df_t = run_traced_acor(o, rng, lo_vec, hi_vec, max_fe=MAX_FE, k=K, m=M, q=Q, xi=XI)
        df_t["func"] = fname
        traces[fname] = df_t
        print(
            f"{fname} (seed={SEED}): final FE={df_t['fe'].iloc[-1]}, "
            f"final best_err={df_t['best_error'].iloc[-1]:.3e}, "
            f"final mean_sigma={df_t['mean_sigma'].iloc[-1]:.3e}"
        )

    df_all = pd.concat(traces.values(), ignore_index=True)
    df_all.to_csv(os.path.join(ROOT, "l5_archive_trace.csv"), index=False)

    # Create a two-panel figure: top = mean guide width, bottom = best-so-far error
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, dpi=300)

    colors = {"F2": "#1f77b4", "F5": "#d62728"}
    labels = {
        "F2": "F2 (Shifted Schwefel 1.2, interior optimum)",
        "F5": "F5 (Schwefel 2.6, optimum on bounds)",
    }

    for fname in ("F2", "F5"):
        df_f = traces[fname]
        ax1.loglog(df_f["fe"], df_f["mean_sigma"], color=colors[fname], lw=1.7, label=labels[fname])
        ax2.loglog(df_f["fe"], np.maximum(df_f["best_error"], 1e-30), color=colors[fname], lw=1.7, label=labels[fname])

    ax1.axhline(1e-12, color="black", linestyle=":", lw=1.2, label=r"Width floor ($10^{-12}$)")
    ax1.set_ylabel(r"Mean chosen guide width $\bar{\sigma}$")
    ax1.set_title(r"$\mathrm{ACO}_{\mathbb{R}}$ Archive Dynamics ($D=10$, seed 1, $q=0.1, \xi=0.85, k=20$)")
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    ax2.set_xlabel("Function Evaluations (FE)")
    ax2.set_ylabel("Best-so-far error $f(x^*) - f^*$")
    ax2.set_xlim(left=K, right=MAX_FE)

    plt.tight_layout()
    png_path = os.path.join(ROOT, "fig_task7_archive.png")
    pdf_path = os.path.join(ROOT, "fig_task7_archive.pdf")
    plt.savefig(png_path, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved figures:\n - {png_path}\n - {pdf_path}")


if __name__ == "__main__":
    main()
