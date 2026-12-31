import sys, numpy as np, model as m, time
from scenes import scene
names=sys.argv[1].split(','); rhos=[float(r) for r in sys.argv[2].split(',')]; T=float(sys.argv[3]); rules=sys.argv[4].split(',')
first=len(sys.argv)>5 and 'first' in sys.argv[5]
for name in names:
  for rho in rhos:
    s,P,x0=scene(name,rho); t0=time.time(); ts=np.linspace(0,T,7)[1:]
    m.QR=False; Pt,xt=m.truth(s,P,x0,T,ts,1e-6 if rho>500 else 1e-7); m.QR='qr' in sys.argv[-1] 
    gmin=lambda q:min(s.gaps(q)); vs=np.abs(xt[-1]).max(); b=np.arange(4*s.n)%4
    # through-flow constants not judged; speeds: worst of U,V, w R
    spd=lambda x:np.concatenate([[x[4*k+1],x[4*k+2],x[4*k+3]*s.R[k]] for k in range(s.n)])
    v0=np.abs(spd(x0)).max()
    print(f'\n== {name} rho {rho:g}: truth gap '+' '.join(f'{gmin(p):.2e}' for p in Pt)+f'  E/E0 {m.energy(s,xt[-1])/m.energy(s,x0):.3f}  speeds '+' '.join(f'{v:.3f}' for v in spd(xt[-1])),flush=True)
    for rule in rules:
      for dt in (.1,.05,.025,.0125,.00625):
        r=m.march(s,P,x0,dt,T,rule,halve=0 if 'nohalf' in sys.argv[-1] else 4,first=first,solver='free' if 'free' in sys.argv[-1] else 'newton')
        t,q,x=r['out'][-1]
        if r['stop']: k=f"STOP {r['stop'][0]:.4g} {r['stop'][1]}"
        else: k=f"gap {gmin(q):.2e} E/E0 {m.energy(s,x)/m.energy(s,x0):.3f} worst speed error {np.abs(spd(x)-spd(xt[-1])).max():.4f} place {np.abs(q-Pt[-1]).max():.4f}"
        rr=r['runs'] or [0]; print(f"{rule:9s} {dt:<8g} {k} | halvings {r['halvings']} runs mean {np.mean(rr):.1f} max {max(rr)} A/gap {r['ratio']:.2f} least gap {min(gmin(o[1]) for o in r['out']):.1e}",flush=True)
