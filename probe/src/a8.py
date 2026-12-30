"""The builder's own form.py (untouched) on a soft block with a slot, load `pry` (slot forced open) beside the others; near = its halving number.
a8.py w:cell:near:lev ...   ;  a8.py ref w ...  writes the test seat's reference beside it"""
import sys,json,time,numpy as np
import gen8
def out(*a): print(*a,flush=True)
def sc(w): return gen8.make('slot',None,name='s-%g'%w,A=2.,H=1.2,w=w,s=.2,y=-.1,c=(4.15,3.05),th=0.,stiff=1e4,rho=0.)
if sys.argv[1]=='ref':
    import os,subprocess
    os.makedirs('sc',exist_ok=True);os.makedirs('refs',exist_ok=True)
    for w in map(float,sys.argv[2:]):
        json.dump(sc(w),open('sc/s-%g.json'%w,'w')); print(subprocess.run([sys.executable,'ref8.py','sc/s-%g.json'%w],capture_output=True,text=True))
else:
    from scene8 import Scene
    import form
    for t in sys.argv[1:]:
        w,cell,near,lev=t.split(':'); S=Scene(sc(float(w))); t0=time.time(); r=form.solve(S,float(cell),near=float(near),lev=int(lev)); P=np.array(r['P']); R=np.load('refs/s-%g.npz'%float(w))['P']; out(f'slot {w} cell {cell} near {near} lev {lev}: numbers {r["n"]}',dict(zip(S.names,['%.1f %%'%(100*(v/z-1)) for v,z in zip(np.diag(P),np.diag(R))])),'warn',r.get('warn'),'%.0f s'%(time.time()-t0))
