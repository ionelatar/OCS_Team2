
import numpy as np
import pandas as pd
import time

from src.core.oracle import Oracle
from src.core.cec05 import make_cec05
from src.algorithms.nelder_mead import nm, nm_restart
from src.algorithms.rs import pure_random_search, localized_random_search


# Algorithms used in Lab 2
ALGS = {
    'NM': nm,
    'NM_restart': nm_restart,
    'PRS': pure_random_search,
    'LRS': lambda o, r: localized_random_search(o, r, sigma=0.05)
}


def run_one(alg, f, D, lo, hi, seed):
    o = Oracle(f, [lo] * D, [hi] * D, max_fe=1000 * D)

    ALGS[alg](o, np.random.default_rng(seed))

    return o.best_f, o.fe, o.trace


if __name__ == '__main__':

    start = time.perf_counter()
    rows = []

    # Task 5(b): Nelder-Mead with restarts
    for D in (5, 10):

        F, (lo, hi) = make_cec05(D)

        for fname, f in F.items():

            for seed in range(1, 26):

                err, fe, _ = run_one(
                    'NM_restart',
                    f,
                    D,
                    lo,
                    hi,
                    seed
                )

                rows.append((
                    'NM_restart',
                    fname,
                    D,
                    seed,
                    err,
                    fe
                ))

                print(
                    f"NM_restart | {fname} | D={D} | "
                    f"seed={seed} | error={err:.6e} | FE={fe}"
                )

    df = pd.DataFrame(
        rows,
        columns=['alg', 'func', 'D', 'run', 'error', 'fe']
    )

    df.to_csv('l2_nm_restart_results.csv', index=False)

    elapsed = time.perf_counter() - start

    print("\nExperiment completed!")
    print(f"Results saved in l2_nm_restart_results.csv")
    print(f"Runtime: {elapsed:.2f} s")
