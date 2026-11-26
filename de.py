import numpy as np
def de(oracle, rng, NP=None, F=0.5, CR=0.9, strategy='rand/1', xover='bin'):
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
