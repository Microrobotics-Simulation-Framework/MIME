"""straight surfaces: three materials at a point (Y), two side by side (W), thin gas layer (G); one lattice stream function everywhere + one-sided inner functions + inner scalar"""
import sys, json, time, numpy as np
import ten; from ten import *; from lf import h_sum; import sq
class TL(ten.T):
    def __init__(s,lay,n,xc,yc,opt): super().__init__(lay,n,xc,yc,False); s.opt=opt
    def names(s): return [("out",s.N1)]+[(f"k{r}",s.N1) for r in s.comp if "k" in s.opt]+[(f"p{r}",s.N1) for r in s.comp]+([("q",1)] if s.q else [])
    def fields(s,r,X):
        ix,B=spl2(s.S,X); I,Jx=ix//(s.n+3),ix%(s.n+3); cl=(I>1)&(I<s.n+1)&(Jx>1)&(Jx<s.n+1); out=[("out",ix,[np.where(cl,a,0) for a in vel_psi(B)])]
        if r in s.comp:
            sd={'W1':(1,0,1,1),'W2':(0,1,1,1),'G1':(1,1,1,0),'Y1':(1,0,1,0),'Y2':(0,1,1,0)}[f'{s.lay}{r}']; wal=[w for w,k in zip([lin(X,1,0,0),lin(X,-1,0,1),lin(X,0,1,0),lin(X,0,-1,1)],sd) if k]; key={s.sf[i][:2] for i in s.rs[r]}
            for ax,p in sorted(key): g=np.sign(X[0,ax]-p); wal.append(lin(X,g*(ax==0),g*(ax==1),-g*p))
            W=h_sum(wal).pw(-1).ex()
            if "k" in s.opt: out.append((f"k{r}",ix,vel_psi(W*W*B)))
            out.append((f"p{r}",ix,Space.gradphi(None,W,B)))
        if s.q: out.append(("q",None,[u for nme,_,u in super().fields(r,X) if nme=="q"][0]))
        return out
if __name__=="__main__":
    a=sys.argv; lay=a[1]; yc=float(a[2]); S1,S2,m1,m2=[float(v) for v in a[3].split(",")]; xc=.47; S=[0,S1,S2]; mu=[1.,m1,m2]
    for w in ("fB","pin"):
        f=fB if w=="fB" else None; pin=None if w=="fB" else [None,1.,None] if lay!="G" else [None,lambda X: np.cos(3*X[:,0]),None]
        R=[truth(lay,xc,yc,S,mu,10.,pin,f,p)[0] for p in (6,9)]; print("TRUTH",*a[1:4],w,repr(R[1]),"%.1e"%(R[0]/R[1]-1),flush=True)
        for o in a[5].split(","):
            for n in [int(x) for x in a[4].split(",")]:
                t=time.time(); s=TL(lay,n,xc,yc,o); Q=s.quad(n,10); y,r=sq.solve(s,Q,mu,S,10.,f,pin,None,n<=32)
                print("ROW",*a[1:4],w,o,n,"err %.3e"%(1-r["P"]/R[1]),json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
