import numpy as np

# DE/rand/1/bin with asynchronous replacement
def my_de(oracle, rng, NP=None, F=0.5, CR=0.9):
    D = len(oracle.lb)
    lb, ub = oracle.lb, oracle.ub
    NP = NP or 10 * D
    P = rng.uniform(lb, ub, (NP, D))
    try:
        fit = np.array([oracle(x) for x in P])
        while True:
            for i in range(NP):
                # pick 3 distinct indices different from i
                idx = [j for j in range(NP) if j != i]
                r1, r2, r3 = rng.choice(idx, 3, replace=False)
                v = np.clip(P[r1] + F * (P[r2] - P[r3]), lb, ub)

                # binomial crossover, force at least one gene from mutant
                mask = rng.random(D) < CR
                mask[rng.integers(D)] = True
                u = np.where(mask, v, P[i])

                # replace right away if trial is better or equal
                fu = oracle(u)
                if fu <= fit[i]:
                    P[i], fit[i] = u, fu
    except StopIteration:
        pass
    return oracle.best_x, oracle.best_f


if __name__ == "__main__":
    from src.core.oracle import Oracle
    from src.core.cec05 import make_cec05
    from src.algorithms.differential_evolution.de import de

    D = 10
    MaxFE = 10000
    F_all, (lo, hi) = make_cec05(D)
    funcs = ['F1', 'F2', 'F3', 'F4', 'F5']

    # task 4: check my_de against de.py
    print("Task 4: my_de vs de.py")
    print("Func | my_de     | de.py")
    for fname in funcs:
        f = F_all[fname]
        e_my, e_ref = [], []
        for seed in range(1, 26):
            o1 = Oracle(f, [lo]*D, [hi]*D, max_fe=MaxFE)
            my_de(o1, np.random.default_rng(seed))
            e_my.append(o1.best_f)

            o2 = Oracle(f, [lo]*D, [hi]*D, max_fe=MaxFE)
            de(o2, np.random.default_rng(seed))
            e_ref.append(o2.best_f)
        print(f"{fname:4s} | {np.median(e_my):.3e} | {np.median(e_ref):.3e}")