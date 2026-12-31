"""how many answers has one step? pair of discs, gap g, sliding way so that A = way^2/(2d) = a g, normal momentum q x the film's k g^-.5"""
import sys, numpy as np, model as m
from scenes import pair
rho=float(sys.argv[1]); dt=float(sys.argv[2]); s=m.Sys([.8,.8],rho); mr=s.M[1]/2; k=13.33*.4**1.5; rng=np.random.default_rng(3)
for g in (1e-2,1e-3,1e-4):
    P0=pair(g).ravel(); d=1.6+g; n=(P0[:2]-P0[2:])/d; t=np.array([n[1],-n[0]]); K0=s.K(P0)
    for rule in ('end','half'):
        print(f'\nrho {rho:g} step {dt} gap {g:g} {rule}: rows q = -.5 0 .3 1 2 4; columns A/gap .2 .5 .8 .95 1.05 1.2 1.6 3 10 (no.: gaps end/start)')
        for q in (-.5,0,.3,1,2,4):
            row=[]
            for a in (.2,.5,.8,.95,1.05,1.2,1.6,3,10):
                vt=np.sqrt(2*a*g*d)/dt; vn=q*k*g**-.5/mr; v=vt*t-vn*n; x=np.zeros((2,4)); x[0,1:3]=v/2; x[1,1:3]=-v/2; x0=m.quiet(s,P0.reshape(2,2),x)
                found=[]
                for tr in range(36):
                    if tr==0: gg=None
                    else:   # guesses spread over gaps from 1e-3 to 1e3 of g and over the way
                        ge=g*10**rng.uniform(-3,3); th=rng.uniform(-.2,1.3)*vt*dt/d; ge=min(ge,.5)
                        nn=n*np.cos(th)+t*np.sin(th); c=P0.reshape(2,2).mean(0); r=nn*(1.6+ge)/2; gg=np.concatenate([c+r,c-r])
                    try: P1,_=m.step1(s,P0,x0,dt,rule,gg,K0)
                    except (m.NoAnswer,np.linalg.LinAlgError): continue
                    g1=np.hypot(*(P1[:2]-P1[2:]))-1.6
                    if g1>0 and not any(abs(g1/f-1)<1e-3 for f in found): found.append(g1)
                row.append(f"{len(found)}:"+'/'.join(f'{f/g:.3g}' for f in sorted(found)))
            print(f'q {q:4g} | '+' | '.join(row),flush=True)
