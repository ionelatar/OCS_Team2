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
    from oracle import Oracle
    from cec05 import make_cec05
    from de import de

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

    # task 5: run all 5 configs from table 4
    configs = [
        ("DE/rand/1/bin, F=0.5, CR=0.9", dict(strategy='rand/1', xover='bin', F=0.5, CR=0.9)),
        ("DE/best/1/bin",                dict(strategy='best/1', xover='bin', F=0.5, CR=0.9)),
        ("DE/current-to-best/1/bin",     dict(strategy='current-to-best/1', xover='bin', F=0.5, CR=0.9)),
        ("DE/rand/1/bin, CR=0.1",        dict(strategy='rand/1', xover='bin', F=0.5, CR=0.1)),
        ("DE/rand/1/exp, CR=0.9",        dict(strategy='rand/1', xover='exp', F=0.5, CR=0.9)),
    ]

    print("\nTask 5: Table 4 (median and successes/25)")
    header = f"{'Configuration':28s} | " + " | ".join(f"{fn:13s}" for fn in funcs)
    print(header)
    for name, kw in configs:
        row = []
        for fname in funcs:
            f = F_all[fname]
            errs = []
            for seed in range(1, 26):
                o = Oracle(f, [lo]*D, [hi]*D, max_fe=MaxFE)
                de(o, np.random.default_rng(seed), **kw)
                errs.append(o.best_f)
            med = np.median(errs)
            succ = sum(e < 1e-8 for e in errs)
            row.append(f"{med:.2e} ({succ:2d})")
        print(f"{name:28s} | " + " | ".join(row))

    # task 5 q3: test smaller population NP=5D on F1
    errs_5d = []
    for seed in range(1, 26):
        o = Oracle(F_all['F1'], [lo]*D, [hi]*D, max_fe=MaxFE)
        de(o, np.random.default_rng(seed), NP=5*D, F=0.5, CR=0.9, strategy='rand/1', xover='bin')
        errs_5d.append(o.best_f)
    succ_5d = sum(e < 1e-8 for e in errs_5d)
    print(f"\nTask 5 Q3 - F1 with NP=50: median={np.median(errs_5d):.3e}, successes={succ_5d}/25")