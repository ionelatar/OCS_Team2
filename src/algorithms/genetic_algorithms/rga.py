import numpy as np
def rga(oracle, rng, N=40, pc=0.9, pm=None, alpha=0.5, sel='tournament', elitism=True, sigma=0.1, mut='gauss', xover='blx', b=5.0):
    D=len(oracle.lb); lb,ub=oracle.lb,oracle.ub; pm=pm or 1.0/D
    P=rng.uniform(lb,ub,(N,D))
    try:
        F=np.array([oracle(x) for x in P])
        while True:
            # selection
            if sel=='tournament':
                idx=[min(rng.integers(N,size=2),key=lambda i:F[i]) for _ in range(N)]
            else:  # roulette on 1/(1+f-fmin)
                w=1.0/(1.0+F-F.min()); idx=rng.choice(N,size=N,p=w/w.sum())
            M=P[idx].copy()
            # crossover: BLX-alpha or linear (arithmetic)
            for i in range(0,N-1,2):
                if rng.random()<pc:
                    p1,p2=M[i].copy(),M[i+1].copy()
                    if xover=='blx':
                        lo=np.minimum(p1,p2); hi=np.maximum(p1,p2); I=hi-lo
                        M[i]=rng.uniform(lo-alpha*I,hi+alpha*I); M[i+1]=rng.uniform(lo-alpha*I,hi+alpha*I)
                    else:
                        a=rng.random(); M[i]=a*p1+(1-a)*p2; M[i+1]=(1-a)*p1+a*p2
            # mutation
            mask=rng.random(M.shape)<pm
            if mut=='gauss': M=M+mask*rng.normal(0,sigma*(ub-lb),M.shape)
            elif mut=='nonuniform':                      # Michalewicz: step shrinks with t/T
                t=oracle.fe/oracle.max_fe
                delta=1-rng.random(M.shape)**((1-t)**b)
                up=rng.random(M.shape)<0.5
                M=np.where(mask,np.where(up,M+(ub-M)*delta,M-(M-lb)*delta),M)
            else: M=np.where(mask,rng.uniform(lb,ub,M.shape),M)
            M=np.clip(M,lb,ub)
            FM=np.array([oracle(x) for x in M])
            if elitism:
                b=np.argmin(F); w=np.argmax(FM)
                if F[b]<FM.min(): M[w]=P[b]; FM[w]=F[b]
            P,F=M,FM
    except StopIteration: pass
    return oracle.best_x, oracle.best_f