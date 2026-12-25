"""the frozen present form: places where its list of functions or rows changes, jump of the steady force, kick in motion"""
import sys, numpy as np, iface, present
from fr import sc
def sig(x,g,h):
    S=present.space(sc(x,g),np.array([[0.,0.,0.]]),h,(0.,0.)); return (S.N,S.B.shape[0],tuple(map(tuple,S.tree.L)),tuple(np.bincount(S.leaf[S.has])))
def events(key,a,b,N):
    xs=np.linspace(a,b,N+1); ks=[key(x) for x in xs]; ev=[]
    for p,q,k,l in zip(xs,xs[1:],ks,ks[1:]):
        if k==l: continue
        lo,hi=p,q
        while hi-lo>1e-9:
            z=(lo+hi)/2
            if key(z)==k: lo=z
            else: hi=z
        ev.append((lo+hi)/2)
    return ev
if __name__=="__main__":
    a=sys.argv; m=int(a[1]); g=float(a[2]); part=int(a[3]); of=int(a[4]); h=1/m; w=1/m/of; x0=4.0137+part*w; ev=events(lambda x:sig(x,g,h),x0,x0+w,60//of*1); print("EVENTS P",m,g,part,len(ev),[round(e,5) for e in ev],flush=True)
    for nm,e in [("event",e) for e in ev]+[("quiet",x0+.37*w)]:
        F=[present.rest(sc(e+s*1e-6,g),h)["R"] for s in (-1,1)]; print("STEADY P",m,g,nm,"%.6f"%e,"jump along %.2e approach %.2e"%(F[1][0,0]/F[0][0,0]-1,F[1][1,1]/F[0][1,1]-1),flush=True)
        for d in (1e-2/m,1e-3/m,1e-4/m):
            r=present.path(sc(e-1.5*d,g,(1.,0.),10.),h,dt=d,steps=3); f=r["F"][:,0,0]; print("KICK P",m,g,nm,"%.6f"%e,"step %.0e F0 %.4e kick %.3e"%(d*m,F[0][0,0],(f[1]-(f[0]+f[2])/2)/F[0][0,0]),"forces",*["%.5e"%z for z in f],flush=True)
