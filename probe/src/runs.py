import sys, json, numpy as np, time
from ring import *
def pose(gap,beta=0.,**k): e=R2-R1-gap; return Ring((e*np.cos(beta),e*np.sin(beta)),**k)
def say(**k): print(json.dumps({a:(b.tolist() if hasattr(b,'tolist') else b) for a,b in k.items()}),flush=True)
def swirl(P): # old flow: curl of [(9-r^2)^2]*x/50 : smooth, zero with slope at the room's wall
    X,Y=P; q=9-X*X-Y*Y; k=1/50.
    return k*(q*q-4*X*X*q), k*(-4*X*Y*q)     # psi_x, psi_y
Ring.bg=lambda s,w,a:np.concatenate([0*s.w,0*s.w]+[-np.sqrt(s.w*a/2)*c for c in swirl(s.P)])[:,None]
def film(form,h,**k):
    for g in(1.,.3,.1,.03,.01,.003,.001,.0003,.0001):
        B=ref(g); s=ref(g,ne=40,kt=6)
        for off in((.37,.21),(.05,.6)):
            r=pose(g,h=h,form='T' if form=='T' else 'W',slope=form!='W0',off=(off[0]*h,off[1]*h),nth=480,**k); R=r.solve()
            v=dict(R=np.sort(err(R,B)*100)); r2=pose(g,h=h,form='T' if form=='T' else 'W',slope=form!='W0',off=(off[0]*h,off[1]*h),nth=640,ng=11,nsub=4,**k)
            say(kind='film',form=form,h=h,gap=g,off=off,k=k,err=v['R'],ref=float(np.abs(err(s,B)).max()),points=float(np.abs(err(r2.solve(),R)).max()),least=float(r.ev[0]),kept=r.kept,nf=r.nf,own=100*np.sort(err(pose(g,h=h,**k).solve(parts='own'),B)) if form=='W' else 0)
def steep(form,h,a,path,gap):
    def y(t):
        t=t*h; u=np.array([1.,.6])/np.hypot(1,.6)
        if path=='shift': r=pose(gap,.4,h=h,form=form,off=(.37*h-t*u[0],.21*h-t*u[1]))
        else: r=Ring((.3+t*u[0],-.2+t*u[1]),h=h,form=form)
        E=np.diag(r.solve(a,bg=1 if a else None)); y.k.add(r.kept); return E
    y.k=set(); n=128; T=np.arange(n+1)/n; V=np.array([y(t) for t in T]); m=V.mean(0); V=V/m
    d=np.abs(np.diff(V,axis=0)).max(1); med=np.median(d)*n; S=d.max()*n; out=[]
    oddness=np.array([d[i]-np.median(d[max(0,i-3):i+4]) for i in range(n)])
    for i in np.argsort(-oddness)[:3]:
        lo,hi,vl,vh=T[i],T[i+1],V[i],V[i+1]
        while hi-lo>1e-6:
            t=np.linspace(lo,hi,5); v=[vl]+[y(q)/m for q in t[1:-1]]+[vh]; e=np.array([np.abs(v[j+1]-v[j]).max() for j in range(4)]); j=int(np.argmax(e))
            lo,hi,vl,vh=t[j],t[j+1],v[j],v[j+1]; out.append((hi-lo,e[j]))
    J=max(o[1] for o in out if o[0]<2e-6)
    big=[o[1]/o[0] for o in out if o[1]>1e-4]+[S]
    D2=np.abs(V[2:]-2*V[1:-1]+V[:-2]); D2=D2-np.median(D2,0)
    say(kind='steep',form=form,h=h,a=a,path=path,gap=gap,S=S/med,Sfine=max(o[1]/o[0] for o in out)/med,jump=J,spread=np.ptp(V,axis=0),median_change_per_cell=med,kink=D2.max(0)*n,kept=sorted(y.k))
def poses(seed,n,h=1.,a=0.):
    rng=np.random.default_rng(seed); G=10**np.linspace(-4,0,13); C={}
    for i in range(n):
        g=G[rng.integers(13)]; b=rng.uniform(0,2*np.pi); off=rng.uniform(0,h,2); c2=rng.uniform(-3,3,2); rot=rng.uniform(0,2*np.pi)
        e=R2-R1-g; r=Ring((c2[0]+e*np.cos(b),c2[1]+e*np.sin(b)),c2,h=h,off=off,rot=rot)
        if g not in C: C[g]=ref(g)
        Q=np.array([[np.cos(b),-np.sin(b),0],[np.sin(b),np.cos(b),0],[0,0,1]]); B=Q@C[g]@Q.T
        R={d:r.solve(a,drop=d) for d in(1e-8,1e-10,1e-12,1e-14)}; k={}
        for d in R: r.solve(a,drop=d); k[d]=r.nf-r.kept
        A=r.rows(np.concatenate([r.own,r.B],2),a); s=np.sqrt((A**2).sum(0)); m=s>1e-140; no=int(m[:r.own.shape[2]].sum()); A=A[:,m]/s[m]
        def orth(M):
            w,V=np.linalg.eigh(M.T@M); q=w>1e-12*w[-1]; return M@(V[:,q]/np.sqrt(w[q]))
        co=np.linalg.svd(orth(A[:,:no]).T@orth(A[:,no:]),compute_uv=False)[0]
        say(kind='pose',h=h,gap=g,least=float(r.ev[0]),n=[int((r.ev<z*r.ev[-1]).sum()) for z in(1e-6,1e-8,1e-10,1e-12)],drop={str(d):float(np.abs(err(R[d],R[1e-14])).max()) for d in(1e-8,1e-10,1e-12)},cut={str(d):k[d] for d in k},err=float(np.abs(err(R[1e-12],B)).max()),cos=float(1-co))
def closing(h=1.,drop=1e-12,fine=0):
    """gap closing in small ratios: does the count of kept functions change, and what does the energy do there"""
    q=dict(nth=640,ng=16) if fine else {}
    G=10**np.linspace(-1,-5,161); out=[]
    for g in G: r=pose(g,.4,h=h,**q); R=r.solve(drop=drop); out.append((g,r.kept,r.nf,np.diag(R)*np.array([g**1.5,g**.5,g**.5])))
    ev=[]
    for p,q in zip(out[:-1],out[1:]):
        if p[1]!=q[1]:
            lo,hi=q[0],p[0]; kl=q[1]
            for _ in range(24):
                m=np.sqrt(lo*hi); r=pose(m,.4,h=h,**q); r.solve(drop=drop)
                if r.kept==kl: lo=m
                else: hi=m
            A=pose(lo,.4,h=h,**q).solve(drop=drop); B=pose(hi,.4,h=h,**q).solve(drop=drop); ev.append((p[0],p[1],q[1],float(np.abs(err(A,B)).max()),hi/lo-1))
    say(kind='closing',h=h,drop=drop,events=ev,kept=[(o[0],o[1],o[2]) for o in out[::20]])
if __name__=='__main__':
    c=sys.argv[1]; k=eval('dict(%s)'%(sys.argv[2] if len(sys.argv)>2 else '')); t=time.time(); globals()[c](**k); say(done=c,s=round(time.time()-t))
