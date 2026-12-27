"""builder's look (not a score): python look.py REFDIR h SCENE ..  -> % off the neutral reference"""
import sys,time,json,numpy as np
sys.path.append(sys.argv[1]); import mscene as ms, mref, mform_r6mt2 as f, mjudge
O=ms.openset(); h=float(sys.argv[2])
def bars(n):
    """long sheets: long:LENGTH:c or v:mu"""
    _,L,k,mu=n.split(':'); return ms.scene(n,ms.PLAIN if float(L)<4 else [[0,0],[10,0],[10,4.5],[0,4.5]],[(ms.bar(3 if float(L)<4 else 5,2,float(L),.05),ms.mat(float(mu),lam=3. if k=='c' else None))],[1] if k=='c' else ())
if __name__=='__main__':
    for n in sys.argv[3:]:
        sc=O[n] if n in O else bars(n); t=time.time()
        try: a=f.solve(sc,h)
        except NotImplementedError as e: print(n,'cannot',e,flush=True); continue
        dt=time.time()-t; r=mref.sample(sc,mref.Ref(sc,.5)); z=mjudge.score(sc,a,r); print(n,'h',h,json.dumps(z),a.info,'%.0f s'%dt,flush=True)
