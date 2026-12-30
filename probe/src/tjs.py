import sys; sys.path.insert(0,'r8ref'); import form3j as f3, numpy as np, traceback; from scene3 import Scene3
P={}
for n in sys.argv[1:]:
    try: r=f3.solve(Scene3('r8ref/scenes3/%s.json'%n),1.,hb=1.,ng=2); P[n]=np.diag(r['P']); print(n,r['n'],{k:v for k,v in r.items() if k in ('warn','gib')},P[n].round(5),flush=True)
    except Exception: traceback.print_exc()
v=list(P.values())
if len(v)==2 and len(v[0])==len(v[1]): print('ratio-1 %',(100*(v[1]/v[0]-1)).round(3))
