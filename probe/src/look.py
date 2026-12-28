"""quick look: python look.py h ox oy SCENE ..  loads one by one against the reference"""
import sys,time,importlib,numpy as np,mscene as ms,mref,mjudge
np.set_printoptions(precision=5,suppress=True,linewidth=200)
import os; F=importlib.import_module(os.environ.get('FORM','mform_r6mt3')); h=float(sys.argv[1]); off=(float(sys.argv[2]),float(sys.argv[3])); O=ms.openset()
for n,O in ((n,{n:s}) for n,s in mjudge.scenes(sys.argv[4:])):
    t=time.time(); o=F.solve(O[n],h=h,off=off); t1=time.time()-t; r=mref.sample(O[n],mref.Ref(O[n],.4 if any(b['mat']['lam'] is not None for b in O[n]['bodies']) else .7)); z=mjudge.score(O[n],o,r); print(n,'%.0fs'%t1,{k:v for k,v in o.info.items() if k in('unknowns','dropped','points')},{k:(np.round(100*np.array(v),2).tolist() if k!='bad' else v) for k,v in z.items()},flush=True)
