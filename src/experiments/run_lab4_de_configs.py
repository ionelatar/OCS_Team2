import numpy as np
from src.core.oracle import Oracle
from src.core.cec05 import make_cec05
from src.algorithms.differential_evolution.de import de

D = 10
MaxFE = 10000
F_all, (lo, hi) = make_cec05(D)
funcs = ['F1', 'F2', 'F3', 'F4', 'F5']

# 5 DE configs for table 4
configs = [
    ("DE/rand/1/bin, F=0.5, CR=0.9", dict(strategy='rand/1', xover='bin', F=0.5, CR=0.9)),
    ("DE/best/1/bin",                dict(strategy='best/1', xover='bin', F=0.5, CR=0.9)),
    ("DE/current-to-best/1/bin",     dict(strategy='current-to-best/1', xover='bin', F=0.5, CR=0.9)),
    ("DE/rand/1/bin, CR=0.1",        dict(strategy='rand/1', xover='bin', F=0.5, CR=0.1)),
    ("DE/rand/1/exp, CR=0.9",        dict(strategy='rand/1', xover='exp', F=0.5, CR=0.9)),
]

print("Task 5: Table 4 (median and successes/25)")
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

# q3: test smaller population NP=5D on F1
errs_5d = []
for seed in range(1, 26):
    o = Oracle(F_all['F1'], [lo]*D, [hi]*D, max_fe=MaxFE)
    de(o, np.random.default_rng(seed), NP=5*D, F=0.5, CR=0.9, strategy='rand/1', xover='bin')
    errs_5d.append(o.best_f)

succ_5d = sum(e < 1e-8 for e in errs_5d)
print(f"\nTask 5 Q3 - F1 with NP=50: median={np.median(errs_5d):.3e}, successes={succ_5d}/25")