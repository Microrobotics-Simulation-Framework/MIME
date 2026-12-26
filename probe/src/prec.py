import numpy as np, sys, json
from ring import *
from runs import pose
def refine(rf,rc):  # coarse spline = sum of fine ones, found by least squares (exact, nested)
    C,*_=np.linalg.lstsq(rf.B[0]*np.sqrt(rf.w)[:,None],rc.B[0]*np.sqrt(rf.w)[:,None],rcond=1e-12); return C
def go(gap,h,mode,a=0.,tol=1e-8):
    r=pose(gap,.4,h=h,nth=max(320,int(320/h/2))); no=r.own.shape[2]; A=r.rows(np.concatenate([r.own,r.B],2),a); b=r.rows(r.lift,a)
    n=np.sqrt((A**2).sum(0)); ok=np.where(n>1e-100)[0]; pos={i:q for q,i in enumerate(ok)}; A=A[:,ok]/n[ok]; G=A.T@A; F=A.T@b
    # places of functions
    cen=[None]
    for l in r.lab[1:]:
        bd,j,k=l; R=(R1,R2)[bd]; na=max(4,int(round(2*np.pi*R/h))); c=(r.c1,r.c2)[bd]; t=2*np.pi*(j+2)/na; cen.append(c+R*np.array([np.cos(t),np.sin(t)]))
    off=np.array([.37,.21]); rng=[np.arange(int(np.floor((r.c2[i]-R2-off[i])/h))-3,int(np.floor((r.c2[i]+R2-off[i])/h))+1) for i in(0,1)]
    nx,ny=len(rng[0]),len(rng[1]); LC=np.array([[off[0]+(i+2)*h,off[1]+(j+2)*h] for j in rng[1] for i in rng[0]])
    pat=[]
    for x in range(nx-3):
        for y in range(ny-3):
            L=[no+(y+q)*nx+x+p for p in range(4) for q in range(4)]; ctr=LC[(y)*nx+x]+1.5*h
            O=[i for i in range(1,no) if np.abs(cen[i]-ctr).max()<1.8*h]
            L=[pos[i] for i in L if i in pos]; O=[pos[i] for i in O if i in pos]
            if not L: continue
            pat+= [L+O] if mode!='apart' else [q for q in(L,O) if q]
    from scipy.interpolate import BSpline
    if mode!='nocoarse':
        # two-scale relation of cubic splines, coarse knots at even fine knots
        def two(rg):
            js=np.arange((rg[0]-4)//2,rg[-1]//2+1); M=np.zeros((len(rg),len(js))); c=np.array([1,4,6,4,1])/8
            for q,j in enumerate(js):
                for m in range(5):
                    i=2*j+m-rg[0]
                    if 0<=i<len(rg): M[i,q]=c[m]
            return M
        K=np.kron(two(rng[1]),two(rng[0])); C=np.zeros((len(n),K.shape[1]+1)); C[0,0]=1; C[no:,1:]=K*n[no:,None]
        C[0,0]=1; C=C[ok]; s=np.sqrt(((A@C)**2).sum(0)); C=C[:,s>1e-10*s.max()]/s[s>1e-10*s.max()]
        cw,cv=np.linalg.eigh(C.T@G@C); m=cw>1e-13*cw[-1]; C=C@cv[:,m]/np.sqrt(cw[m])
    else: C=np.zeros((len(ok),1)); C[0,0]=1/np.sqrt(G[0,0])
    inv=[]
    for p in pat:
        w,v=np.linalg.eigh(G[np.ix_(p,p)]); m=w>1e-13*w[-1]; inv.append((p,(v[:,m]/w[m])@v[:,m].T))
    def M(x):
        z=np.zeros_like(x)
        for p,I in inv: z[p]+=I@(x[p]-G[p]@z)
        z+=C@(C.T@(x-G@z))
        for p,I in inv[::-1]: z[p]+=I@(x[p]-G[p]@z)
        return z
    w,v=np.linalg.eigh(G); m=w>1e-14*w[-1]; steps=[]
    for q in range(3):
        f=F[:,q]; xs=(v[:,m]/w[m])@(v[:,m].T@f); x=0*f; r_=f.copy(); z=M(r_); p=z.copy(); rz=r_@z; e0=np.sqrt(xs@G@xs)
        for it in range(1,301):
            Gp=G@p; al=rz/(p@Gp); x+=al*p; r_-=al*Gp; d=x-xs
            if np.sqrt(max(0,d@G@d))<tol*e0: break
            z=M(r_); rn=r_@z; p=z+rn/rz*p; rz=rn
        steps.append(it)
    print(json.dumps(dict(gap=gap,h=h,mode=mode,a=a,steps=steps,n=len(ok),patches=len(pat),largest=max(map(len,pat)))),flush=True)
if __name__=='__main__':
    h=float(sys.argv[1]); 
    for a in(0.,1e4):
        for g in(.3,.1,.01,.001):
            for mode in('joint','nocoarse','apart'): go(g,h,mode,a)
