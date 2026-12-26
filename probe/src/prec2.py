"""Same space, other ways to solve: own functions eliminated first (S), wider joint patches (L)."""
import inspect,prec,numpy as np,sys,json
src=inspect.getsource(prec.go).split("    w,v=np.linalg.eigh(G); m=w>1e-14")[0].replace('def go(','def parts(')+"    return G,F,ok,no,C,pat,cen,LC,nx,ny,pos,A,b\n"
exec(src,prec.__dict__)
def pcg(G,f,M,xs,tol=1e-8,top=300):
    x=0*f; r=f.copy(); z=M(r); p=z.copy(); rz=r@z; e0=np.sqrt(abs(xs@G@xs))
    for it in range(1,top+1):
        q=G@p; al=rz/(p@q); x+=al*p; r-=al*q; d=x-xs
        if np.sqrt(max(0,d@G@d))<tol*e0: return it
        z=M(r); rn=r@z; p=z+rn/rz*p; rz=rn
    return top
def sweep(G,pat,C):
    inv=[]
    for p in pat:
        w,v=np.linalg.eigh(G[np.ix_(p,p)]); m=w>1e-13*w[-1]; inv.append((p,(v[:,m]/w[m])@v[:,m].T))
    def M(x):
        z=np.zeros_like(x)
        for p,I in inv: z[p]+=I@(x[p]-G[p]@z)
        z+=C@(C.T@(x-G@z))
        for p,I in inv[::-1]: z[p]+=I@(x[p]-G[p]@z)
        return z
    return M
def pinv(G,f,cut=1e-14):
    w,v=np.linalg.eigh(G); m=w>cut*w[-1]; return (v[:,m]/w[m])@(v[:,m].T@f)
def go(gap,h,a):
    out={}
    G,F,ok,no,C,pat,cen,LC,nx,ny,pos,A,b=prec.parts(gap,h,'joint',a)
    n1=len([i for i in ok if i<no]); X=pinv(G,F); out['joint']=[pcg(G,F[:,q],sweep(G,pat,C),X[:,q]) for q in range(3)]
    # S
    w,v=np.linalg.eigh(G[:n1,:n1]); O=(v/w)@v.T; H=G[n1:,n1:]-G[n1:,:n1]@O@G[:n1,n1:]; H=(H+H.T)/2; f=F[n1:]-G[n1:,:n1]@O@F[:n1]
    s=1/np.sqrt(np.diag(H)); H=s[:,None]*H*s; f=s[:,None]*f
    P=[[i-n1 for i in p if i>=n1] for p in pat]; Cs=C[n1:]/s[:,None]; cw,cv=np.linalg.eigh(Cs.T@H@Cs); m=cw>1e-10*cw[-1]; Cs=Cs@cv[:,m]/np.sqrt(cw[m])
    X=pinv(H,f); out['S']=[pcg(H,f[:,q],sweep(H,P,Cs),X[:,q]) for q in range(3)]; w=np.linalg.eigvalsh(H); out['S_least']=float(w[0]/w[-1])
    out['S_nocoarse']=[pcg(H,f[:,q],sweep(H,P,0*Cs[:,:1]),X[:,q]) for q in range(3)]
    # L
    pl=[]
    for x in range(0,nx-5):
        for y in range(0,ny-5):
            L=[pos[no+(y+q)*nx+x+p] for p in range(6) for q in range(6) if no+(y+q)*nx+x+p in pos]; ctr=LC[y*nx+x]+2.5*h
            pl.append(L+[pos[i] for i in range(1,no) if i in pos and np.abs(cen[i]-ctr).max()<2.8*h])
    X=pinv(G,F); out['L']=[pcg(G,F[:,q],sweep(G,pl,C),X[:,q]) for q in range(3)]
    print(json.dumps(dict(gap=gap,h=h,a=a,n=len(G),**out)),flush=True)
for g,a in((.1,0.),(.01,0.),(.1,1e4)): go(g,float(sys.argv[1]),a)
