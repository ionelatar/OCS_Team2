"""ACO_R: ant colony optimization for continuous box-constrained problems.
Socha and Dorigo (2008), EJOR 185(3):1155-1173. Starter code for Lab 5.
The oracle follows the Lab 1/Lab 2 interface: attributes lb, ub, max_fe,
fe, exhausted; calling oracle(x) returns f(x) and raises StopIteration
when the budget is spent.
"""
import sys
import time
import numpy as np


def aco_r(oracle, rng, k=50, m=10, q=0.5, xi=0.85, history=None):
    """k: archive size, m: ants per iteration, q: locality, xi: convergence speed."""
    lb = np.asarray(oracle.lb, dtype=float)
    ub = np.asarray(oracle.ub, dtype=float)
    D = lb.size

    # Initial archive: k uniform samples, sorted from best to worst.
    A = rng.uniform(lb, ub, size=(k, D))
    fA = np.array([oracle(x) for x in A])
    order = np.argsort(fA)
    A, fA = A[order], fA[order]

    # Rank weights: rank 1 (best) gets the largest weight.
    ranks = np.arange(1, k + 1)
    w = np.exp(-((ranks - 1) ** 2) / (2.0 * (q * k) ** 2)) / (q * k * np.sqrt(2.0 * np.pi))
    p = w / w.sum()

    while not getattr(oracle, "exhausted", oracle.fe >= oracle.max_fe):
        # Step 1: each ant chooses a guide solution and samples around it.
        new = np.empty((m, D))
        mean_widths = []
        for ant in range(m):
            l = int(rng.choice(k, p=p))
            # Step 2: width = xi * mean distance to the other archive members.
            sigma = xi * np.abs(A - A[l]).sum(axis=0) / (k - 1)
            sigma = np.maximum(sigma, 1e-12)
            mean_widths.append(float(np.mean(sigma)))
            new[ant] = np.clip(rng.normal(A[l], sigma), lb, ub)

        if history is not None:
            best_err = float(getattr(oracle, "best_f", fA[0]))
            history.append((int(oracle.fe), float(np.mean(mean_widths)), best_err))

        # Step 3: evaluate the ants (the oracle may stop the run here).
        fnew = np.array([oracle(x) for x in new])

        # Step 4: keep the k best of archive plus new solutions.
        allX = np.vstack([A, new])
        allF = np.concatenate([fA, fnew])
        keep = np.argsort(allF, kind="stable")[:k]
        A, fA = allX[keep], allF[keep]

    return A[0], fA[0]


def aco(oracle, rng, k=50, m=10, q=0.5, xi=0.85, history=None):
    """Wrapper called by the harness: catches StopIteration when budget is spent."""
    try:
        return aco_r(oracle, rng, k=k, m=m, q=q, xi=xi, history=history)
    except StopIteration:
        return getattr(oracle, "best_x", None), getattr(oracle, "best_f", np.inf)


if __name__ == "__main__":
    # Minimal stand-in for the Lab 1 Oracle, for testing only.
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

    D = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    sphere = lambda x: float(np.sum(x ** 2))
    errs, t0 = [], time.time()
    for seed in range(1, 6):
        o = Oracle(sphere, [-100] * D, [100] * D, max_fe=10000 * D)
        aco(o, np.random.default_rng(seed))
        errs.append(o.best_f)
    print(
        f"D={D} sphere, 5 seeds, MaxFE={10000*D}: errors",
        ["%.3g" % e for e in errs],
        "median %.3g" % np.median(errs),
        f"time {time.time()-t0:.1f}s",
    )
