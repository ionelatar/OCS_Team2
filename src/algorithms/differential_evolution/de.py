import numpy as np
import time
import pandas as pd
from core.oracle import Oracle
from core.cec05 import make_cec05


def DE(oracle, rng, NP=None, F=0.5, CR=0.9, strategy='rand/1', xover='bin'):
    D=len(oracle.lb); lb,ub=oracle.lb,oracle.ub; NP=NP or 10*D
    P=rng.uniform(lb,ub,(NP,D))
    try:
        fit=np.array([oracle(x) for x in P])
        while True:
            best=np.argmin(fit)
            for i in range(NP):
                idx=[j for j in range(NP) if j!=i]; r1,r2,r3=rng.choice(idx,3,replace=False)
                if strategy=='rand/1': v=P[r1]+F*(P[r2]-P[r3])
                elif strategy=='best/1': v=P[best]+F*(P[r1]-P[r2])
                elif strategy=='current-to-best/1': v=P[i]+F*(P[best]-P[i])+F*(P[r1]-P[r2])
                v=np.clip(v,lb,ub)
                if xover=='bin':
                    mask=rng.random(D)<CR; mask[rng.integers(D)]=True
                else:
                    mask=np.zeros(D,bool); j=rng.integers(D); L=0
                    while True:
                        mask[(j+L)%D]=True; L+=1
                        if L>=D or rng.random()>=CR: break
                u=np.where(mask,v,P[i]); fu=oracle(u)
                if fu<=fit[i]: P[i],fit[i]=u,fu
    except StopIteration: pass
    return oracle.best_x, oracle.best_f


    
#task5
def run_single_de_run(func, dim, lo, hi, seed, max_fe=10000, **de_kwargs):
    oracle = Oracle(func, [lo] * dim, [hi] * dim, max_fe=max_fe)
    rng = np.random.default_rng(seed)
    DE(oracle, rng, **de_kwargs)
    return oracle.best_f, oracle.fe


def run_table4_experiments(funcs, lo, hi, dim=10, max_fe=10000, seeds=range(1, 26), target=1e-8):
    configs = [
        ("DE/rand/1/bin (F=0.5, CR=0.9)", {"NP": 10 * dim, "F": 0.5, "CR": 0.9, "strategy": "rand/1", "xover": "bin"}),
        ("DE/best/1/bin", {"NP": 10 * dim, "F": 0.5, "CR": 0.9, "strategy": "best/1", "xover": "bin"}),
        ("DE/current-to-best/1/bin", {"NP": 10 * dim, "F": 0.5, "CR": 0.9, "strategy": "current-to-best/1", "xover": "bin"}),
        ("DE/rand/1/bin (CR=0.1)", {"NP": 10 * dim, "F": 0.5, "CR": 0.1, "strategy": "rand/1", "xover": "bin"}),
        ("DE/rand/1/exp (CR=0.9)", {"NP": 10 * dim, "F": 0.5, "CR": 0.9, "strategy": "rand/1", "xover": "exp"}),
    ]

    rows = []
    for cfg_name, params in configs:
        for fname, func in funcs.items():
            for seed in seeds:
                best_err, fe_used = run_single_de_run(func, dim, lo, hi, seed, max_fe=max_fe, **params)
                rows.append({
                    "alg": cfg_name,
                    "func": fname,
                    "D": dim,
                    "run": seed,
                    "error": best_err,
                    "fe": fe_used,
                    "success": best_err < target,
                })

    df = pd.DataFrame(rows)
    df.to_csv("L4_DE_results.csv", index=False)
    print("Saved results to L4_DE_results.csv")
    return df, [name for name, _ in configs]


def print_table4_summary(df, cfg_names, func_names):
    summary = {}
    for cfg_name in cfg_names:
        summary[cfg_name] = {}
        for fname in func_names:
            sub = df[(df["alg"] == cfg_name) & (df["func"] == fname)]
            med = sub["error"].median()
            iqr = sub["error"].quantile(0.75) - sub["error"].quantile(0.25)
            succ = int(sub["success"].sum())
            summary[cfg_name][fname] = f"{med:.3e} (IQR={iqr:.2e}, s={succ})"

    print("\n==Median, IQR, Successes < 1e-8 ==")
    print(pd.DataFrame.from_dict(summary, orient="index").to_string())

#test for question 3
def test_on_f1(f1_func, lo, hi, dim=10, max_fe=10000, seeds=range(1, 26), target=1e-8):
    for factor in (10, 5):
        np_size = factor * dim
        gens = (max_fe - np_size) // np_size
        errs = [
            run_single_de_run(
                f1_func, dim, lo, hi, seed, max_fe=max_fe,
                NP=np_size, F=0.5, CR=0.9, strategy="rand/1", xover="bin"
            )[0]
            for seed in seeds
        ]
        med = np.median(errs)
        iqr = np.percentile(errs, 75) - np.percentile(errs, 25)
        succ = sum(e < target for e in errs)
        print(f"NP={factor}D ({np_size}, {gens} gens): median={med:.3e}, IQR={iqr:.2e}, successes={succ}/25")


if __name__ == "__main__":
    t0 = time.perf_counter()
    D = 10
    MAX_FE = 10000
    SEEDS = range(1, 26)

    funcs, (lo, hi) = make_cec05(D)
    df, cfg_names = run_table4_experiments(funcs, lo, hi, dim=D, max_fe=MAX_FE, seeds=SEEDS)
    print_table4_summary(df, cfg_names, list(funcs.keys()))
    test_on_f1(funcs["F1"], lo, hi, dim=D, max_fe=MAX_FE, seeds=SEEDS)

    print(f"\nElapsed: {time.perf_counter() - t0:.2f} s")
