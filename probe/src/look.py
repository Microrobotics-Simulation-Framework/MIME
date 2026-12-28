"""python look.py h scene ..: short look against the truth"""
import arcsc, xsc, sys, time, numpy as np, mscene as ms, mref, mjudge, mform_r6uni as m, os, pickle, tempfile
h=float(sys.argv[1]); D=os.path.join(tempfile.gettempdir(),'r6uni_ref'); os.makedirs(D,exist_ok=True)
for n,sc in ((n,xsc.get(n)) if n[:2]=='X_' else (n,arcsc.get(n)) if n.split('_')[0] in ('cut',*arcsc.SH) else next(mjudge.scenes([n])) for n in sys.argv[2:]):
    t=time.time(); o=m.solve(sc,h); t=time.time()-t; f=os.path.join(D,n.replace(':','_')+'.pkl')
    if os.path.exists(f): r=pickle.load(open(f,'rb'))
    else: r=mref.sample(sc,mref.Ref(sc,.4 if any(b['mat']['lam'] is not None for b in sc['bodies']) else .7)); pickle.dump(r,open(f,'wb'))
    z=mjudge.score(sc,o,r); p=lambda v:[round(100*x,2) for x in np.atleast_1d(v)]
    print(n,'single',p(z.get('single',0)),'mix',p(z.get('mix',0)),'W',p(z.get('W',0)),'F',p(z.get('F',0)),'vol %.3f'%(100*z.get('vol',0)),'net',p(z.get('net',0)),'inside',p(z.get('squeeze',0)),'flow',p(max(z['flow'])),'near',p(max(z['near'] or [0])),o.info,'%.0fs'%t,flush=True)
