"""The builder's own code (untouched: form.py now, formold.py as committed at 01:07) on a soft block with a cut slot, load `pry` (slot forced open) beside the others.
a8.py WIDTH STIFFNESS version:cell ...   first makes the test seat's reference"""
import sys,json,time,os,subprocess,importlib,numpy as np
import gen8
from scene8 import Scene
def out(*a): print(*a,flush=True)
w,k=float(sys.argv[1]),float(sys.argv[2]); n='s-%g-%g'%(w,k); os.makedirs('sc',exist_ok=True);os.makedirs('refs',exist_ok=True)
sc=gen8.make('slot',None,name=n,A=2.,H=1.2,w=w,s=.2,y=-.1,c=(4.15,3.05),th=0.,stiff=k,rho=0.); json.dump(sc,open('sc/%s.json'%n,'w')); print(subprocess.run([sys.executable,'ref8.py','sc/%s.json'%n],capture_output=True,text=True).stdout)
R=np.load('refs/%s.npz'%n)['P']; S=Scene(sc)
for t in sys.argv[3:]:
    v,cell,*kw=t.split(':'); f=importlib.import_module(v); t0=time.time(); r=f.solve(S,float(cell),**{q.split('=')[0]:float(q.split('=')[1]) for q in kw}); P=np.array(r['P']); out(f'slot {w:g} stiffness {k:g} {t}: numbers {r["n"]}',' '.join('%s %.1f'%(a,100*(x/z-1)) for a,x,z in zip(S.names,np.diag(P),np.diag(R))),'| warnings',r.get('warn'),'%.0f s'%(time.time()-t0))
