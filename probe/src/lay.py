"""flat layer that can change volume, on a wall (y1 = 0) or between two fluids; page's functions and added ones. lay.py y1 thickness inner-viscosity stiffness options lattices"""
import sys, json, time, numpy as np, sem, sq
from fa import *; from lf import h_sum; from ten import fB
class LayS:
    def __init__(s,n,y1,y2,opt): s.n=n; s.y1,s.y2=y1,y2; s.opt=opt; s.S=Sp1(n); s.N1=(n+3)**2
    def names(s): return [("out",s.N1),("p1",s.N1)]+[(c,s.N1) for c in s.opt if c!="x"]
    def fields(s,r,X):
        ix,B=spl2(s.S,X); I,Jx=ix//(s.n+3),ix%(s.n+3); cl=(I>1)&(I<s.n+1)&(Jx>1)&(Jx<s.n+1); out=[("out",ix,[np.where(cl,a,0) for a in vel_psi(B)])]; o=s.opt; ci=(I>1)&(I<s.n+1)&(Jx<s.n+1)&((Jx>1)|(s.y1==0)); cz=lambda f:[np.where(ci,z,0) for z in f]
        side=[lin(X,1,0,0),lin(X,-1,0,1)]; bot,top=lin(X,0,1,0),lin(X,0,-1,1); one=lin(X,0,0,1); cub=lambda h: h*h*3+h*h*h*(-2)
        if r==1:
            dn,up=(lin(X,0,1,-s.y1) if s.y1>0 else bot),lin(X,0,-1,s.y2); W=h_sum(side+[dn,up]).pw(-1); w=W.ex(); out.append(("p1",ix,Space.gradphi(None,w,B)))
            if "k" in o: out.append(("k",ix,vel_psi(w*w*B)))
            if "f" in o: out.append(("f",ix,vel_psi(B)))
            if "r" in o: h=(up.pw(-1)+(dn.pw(-1) if s.y1>0 else 0.))*W; out.append(("r",ix,cz(vel_psi(cub(h).ex()*B))))
            if "u" in o: out.append(("u",ix,cz(vel_psi(cub(up.pw(-1)*W).ex()*B))))
            if "d" in o and s.y1>0: out.append(("d",ix,cz(vel_psi(cub(dn.pw(-1)*W).ex()*B))))
            if "o" in o: q=(dn-up)*(dn+up).pw(-1); out.append(("o",ix,vel_psi((q*W*W).ex()*B)))
        else:
            a=lin(X,0,1,-s.y2) if r==0 else lin(X,0,-1,s.y1); W=h_sum(side+[a,top if r==0 else bot]).pw(-1); h=a.pw(-1)*W
            if "f" in o: out.append(("f",ix,vel_psi(cub(h).ex()*B)))
            for c,q in (("r",1),("u",r==0),("d",r==2)):       # share of the outside: one in the outside itself, zero on the room's walls
                if c in o and q: out.append((c,ix,cz(vel_psi(B))))
        return out
    def quad(s,ng):
        yl=[y for y in (s.y1,s.y2) if y>0]; gl=lambda c:[c+e*.3**k/s.n for e in (-1,1) for k in range(1,7)]; dl=s.y2-s.y1; Q=quad(s.n,[],ng,ng,gl(0)+gl(1),yl+[z for y in yl for z in gl(y)]+[y+e*dl*2.**k for y in yl for e in (-1,1) for k in range(8) if dl*2**k<1/s.n])[0]
        r=np.where(Q[:,1]>s.y2,0,np.where(Q[:,1]>s.y1,1,2)); return {k:Q[r==k] for k in ((0,1,2) if s.y1>0 else (0,1))}
if __name__=="__main__":
    a=sys.argv; y1,dl,mi,S1=map(float,a[1:5]); y2=y1+dl; S=[0,S1,1e7]; mu=[1.,mi,1.]
    gx=[.35**k*.5 for k in range(1,6)]; xb=np.unique(np.r_[0,1,np.linspace(0,1,9),gx,1-np.array(gx)]); yb=[0,1,y2,(y1+y2)/2]+([y1] if y1>0 else []); yb+=[y2+dl*3**k for k in range(30) if y2+dl*3**k<1]+[1-.03,1-.1]+([y1-dl*3**k for k in range(30) if y1-dl*3**k>0]+[.03,.1] if y1>0 else []); yb=np.unique(yb); yb=yb[np.r_[True,np.diff(yb)>1e-9]]
    reg=lambda x,y: 0 if y>y2 else 1 if y>y1 else 2
    for w in ("fB","pin"):
        f=(lambda X,r: fB(X,r)) if w=="fB" else None; pin=None if w=="fB" else [None,lambda X:np.cos(3*X[:,0]),None]
        R=[sem.Sem(sem.tensor(xb,yb,reg),p).solve(mu,S,10.,f,pin) for p in (6,9)]; print("TRUTH",*a[1:5],w,repr(R[1]),"%.1e"%(R[0]/R[1]-1),flush=True)
        for o in a[5].split(","):
            for n in [int(x) for x in a[6].split(",")]:
                t=time.time(); s=LayS(n,y1,y2,o); y,r=sq.solve(s,s.quad(10),mu,S,10.,f,pin,None,n<=24); print("LAY",*a[1:5],w,o,n,"err %.3e"%(1-r["P"]/R[1]),json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
