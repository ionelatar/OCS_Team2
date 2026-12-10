from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.algorithms.genetic_algorithms.rga import rga
from src.core.cec05 import make_cec05
from src.core.oracle import Oracle

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"


def RGA_V1(oracle, rng, N=40, pc=0.9, pm=None, b=5.0):
    D = len(oracle.lb)
    lb = np.asarray(oracle.lb, dtype=float)
    ub = np.asarray(oracle.ub, dtype=float)
    pm = (1.0 / D) if pm is None else pm

    P = rng.uniform(lb, ub, (N, D))
    try:
        F = np.array([oracle(x) for x in P], dtype=float)
        while True:
            # Selection of N parents
            idx = [
                min(rng.integers(N, size=2), key=lambda i: F[i])
                for _ in range(N)
            ]
            M = P[idx].copy()

            # Crossover of consecutive pairs with probability pc
            for i in range(0, N - 1, 2):
                if rng.random() < pc:
                    p1, p2 = M[i].copy(), M[i + 1].copy()
                    a = rng.random()
                    M[i] = a * p1 + (1.0 - a) * p2
                    M[i + 1] = (1.0 - a) * p1 + a * p2

            # Mutation of each gene with probability pm
            mask = rng.random(M.shape) < pm
            t_over_T = oracle.fe / oracle.max_fe
            delta = 1.0 - rng.random(M.shape) ** ((1.0 - t_over_T) ** b)
            towards_ub = rng.random(M.shape) < 0.5
            mutated = np.where(
                towards_ub,
                M + (ub - M) * delta,
                M - (M - lb) * delta,
            )
            M = np.where(mask, mutated, M)

            # Clipping, evaluation of N offspring, and elitism
            M = np.clip(M, lb, ub)
            FM = np.array([oracle(x) for x in M], dtype=float)
            best_parent = int(np.argmin(F))
            worst_child = int(np.argmax(FM))
            if F[best_parent] < FM.min():
                M[worst_child] = P[best_parent]
                FM[worst_child] = F[best_parent]

            P, F = M, FM
    except StopIteration:
        pass
    return oracle.best_x, oracle.best_f


def run_one(alg_fn, f, D, lo, hi, seed, max_fe):
    o = Oracle(f, [lo] * D, [hi] * D, max_fe=max_fe)
    alg_fn(o, np.random.default_rng(seed))
    return o.best_f, o.fe, o.trace


def compare_RGA_VS_RGA_V1(F, lo, hi, D=10, max_fe=10000, seeds=range(1, 26)):
    print("=== Verification (RGA_V1 vs rga.py for V1) ===")
    print("Func | RGA_V1 median | rga.py (V1) median")
    for fname, f in F.items():
        err_my = [run_one(RGA_V1, f, D, lo, hi, s, max_fe)[0] for s in seeds]
        err_ref = [
            run_one(
                lambda o, rng: rga(o, rng, xover="linear", mut="nonuniform", b=5.0),
                f,
                D,
                lo,
                hi,
                s,
                max_fe,
            )[0]
            for s in seeds
        ]
        print(f"{fname:4s} | {np.median(err_my):18.3g} | {np.median(err_ref):18.3g}")


# Task 3
def run_all_variants(F, lo, hi, D=10, max_fe=10000, seeds=range(1, 26)):
    algs = {
        "Reference": lambda o, rng: rga(o, rng),
        "V1 (RGA_V1)": lambda o, rng: RGA_V1(o, rng),
        "V2 (BLX-0.0)": lambda o, rng: rga(o, rng, alpha=0.0),
        "V3 (uniform)": lambda o, rng: rga(o, rng, mut="rand"),
        "V4 (BLX-0.1)": lambda o, rng: rga(o, rng, alpha=0.1),
        "V5 (roulette)": lambda o, rng: rga(o, rng, sel="roulette"),
    }

    rows = []
    for fname, f in F.items():
        for alg_name, alg_fn in algs.items():
            for seed in seeds:
                err, fe, _ = run_one(alg_fn, f, D, lo, hi, seed, max_fe)
                rows.append((alg_name, fname, D, seed, err, fe))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "l4_rga_results.csv"

    df = pd.DataFrame(rows, columns=["alg", "func", "D", "run", "error", "fe"])
    df.to_csv("L4_RGA_V1_results.csv", index=False)

    table3 = (
        df.pivot_table(index="alg", columns="func", values="error", aggfunc="median")
        .reindex(list(algs.keys()))
    )
    print("\n=== Table 3 Medians (D=10, MaxFE=10000, 25 runs) ===")
    print(table3.to_string(float_format=lambda x: f"{x:.3g}"))
    print(f"\nSaved CSV to: {out_csv}")
    return df

def run_one(alg_fn, f, D, lo, hi, seed, max_fe=10000):
    o = Oracle(f, [lo] * D, [hi] * D, max_fe=max_fe)
    alg_fn(o, np.random.default_rng(seed))
    return o.best_f, o.fe, o.trace
if __name__ == "__main__":
    start = time.perf_counter()
    D = 10
    MAX_FE = 10000
    F, (lo, hi) = make_cec05(D)

    compare_RGA_VS_RGA_V1(F, lo, hi, D=D, max_fe=MAX_FE)
    run_all_variants(F, lo, hi, D=D, max_fe=MAX_FE)

    elapsed = time.perf_counter() - start
    print(f"\nRuntime: {elapsed:.2f} s")
