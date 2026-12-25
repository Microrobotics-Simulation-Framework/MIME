"""Test arms: bend, big, energy, joint, spin, swing, stiff, scalar."""
import sys,json
from sl import *
import scipy.sparse as sp, scipy.sparse.linalg as sl_
def out(**k): print(json.dumps(k,default=float),flush=True)
def lin(m,K,mu=1.):
    law=Law(m,mu,K); z=0.*m.X.ravel(); mem=(0.*m.w[...,None,None]*I2,0*m.w)
    ke=law.force(m.X.ravel(),z,mem,0,'mean','ke')[1]; n=2*m.n
    i=np.repeat(m.dof[:,:,None],14,2).ravel(); j=np.repeat(m.dof[:,None,:],14,1).ravel(); return sp.csr_matrix((2*ke.ravel(),(i,j)),(n,n))
def endload(X,L):
    e=np.where(abs(X[:,0]-L)<1e-9)[0]; e=e[np.argsort(X[e,1])]; f=np.zeros(2*len(X)); y=X[e,1]
    for a in range(0,len(e)-2,2):
        h=y[a+2]-y[a]; f[2*e[a]+1]+=h/6; f[2*e[a+1]+1]+=4*h/6; f[2*e[a+2]+1]+=h/6
    return f/f.sum()
def tip(m,K):
    A=lin(m,K); f=endload(m.X,1.); fr=np.where(np.repeat(m.X[:,0]>1e-9,2))[0]
    return f[fr]@sl_.spsolve(A[fr][:,fr].tocsc(),f[fr])
def tip3(t,nx,ny,K):
    """straight three-node triangles, control"""
    m=strip(1,t,nx,ny,mass=False); X=m.X; r=-np.ones(m.n,int); c=np.unique(m.E[:,:3]); r[c]=range(len(c)); E=r[m.E[:,:3]]; X=X[c]; n=2*len(c); A=np.zeros((n,n))
    for e in E:
        P=np.c_[np.ones(3),X[e]]; B=np.linalg.inv(P)[1:]; a=np.linalg.det(P)/2; b=np.zeros((3,6)); b[0,::2]=B[0]; b[1,1::2]=B[1]; b[2,::2]=B[1]; b[2,1::2]=B[0]
        D=np.diag([2.,2.,1.]); D[:2,:2]+=K; q=np.c_[2*e,2*e+1].ravel(); A[np.ix_(q,q)]+=a*b.T@D@b
    f=np.zeros(n); e=np.where(X[:,0]>1-1e-9)[0]; f[2*e+1]=1/ny; f[2*e[[0,-1]]+1]=.5/ny; fr=np.where(np.repeat(X[:,0]>1e-9,2))[0]
    return f[fr]@np.linalg.solve(A[np.ix_(fr,fr)],f[fr])
def bend(t,K):
    N=max(24,int(round(3/t))); r1=tip(strip(1,t,N,4,mass=False),K); ref=tip(strip(1,t,int(1.5*N),6,mass=False),K); out(t=t,K=K,ref=ref,referr=r1/ref-1)
    for ny in (1,2):
        for asp in (1,2,4,8,16):
            nx=int(round(ny/t/asp))
            if nx<1: continue
            row={}
            for nm,k in (('alt',{}),('same',dict(flip=False)),('shear1',dict(shear=1.)),('shear2',dict(shear=2.)),('jit',dict(jit=.25,seed=1)),('jit2',dict(jit=.25,seed=2))):
                try: row[nm]=100*(tip(strip(1,t,nx,ny,mass=False,**k),K)/ref-1)
                except AssertionError: row[nm]=None
            if t*nx/ny<=50: row['t3']=100*(tip3(t,nx,ny,K)/ref-1)
            out(t=t,K=K,ny=ny,asp=1/t/nx*ny,nx=nx,**row)
def bigb(m,K,P,n=16):
    law=Law(m,1.,K); f=endload(m.X,1.); fr=np.where(np.repeat(m.X[:,0]>1e-9,2))[0]; x=m.X.ravel().copy(); mem=(0.*m.w[...,None,None]*I2,0*m.w)
    for k in range(1,n+1):
        for it in range(40):
            # slope at the current place: end rule with zero move
            o=law.force(x,0*x,mem,0,'end'); R=o[0]-P*k/n*f; u=np.zeros_like(x); u[fr]=np.linalg.solve(o[2][np.ix_(fr,fr)],-R[fr]); al=1.
            while al>1e-6 and law.force(x,al*u,mem,0,'end',False) is None: al/=2
            al=min(al,.2/max(abs(u).max(),.2)); x+=al*u
            if abs(u).max()<1e-10: break
        else: return None
    X=x.reshape(-1,2); e=np.where(abs(m.X[:,0]-1)<1e-9)[0]; e=e[np.argsort(m.X[e,1])]; d=X[e[-1]]-X[e[0]]
    return f@(x-m.X.ravel()),float(np.arctan2(-d[0],d[1]))
def big(t,K):
    P=4*t**3/3*(1.5)*1.3; ref=bigb(strip(1,t,int(3/t),3),K,P); out(big=1,t=t,K=K,ref=ref)
    for ny in (1,2):
        for asp in (1,2,4,8):
            for sh in (0,1.):
                nx=int(round(ny/t/asp))
                try: q=bigb(strip(1,t,nx,ny,shear=sh*.4),K,P)
                except AssertionError: continue
                out(big=1,t=t,K=K,ny=ny,asp=asp,shear=sh*.4,err=None if q is None else 100*(q[0]/ref[0]-1),turn=q and q[1])
def cen(m,v): c=m.M1.sum(0); return v-(c@v)/c.sum()
def energy(K,case):
    """a body crushed, turning and wriggling; largest rise of energy and of energy plus store"""
    m=strip(1,1,3,3) if case!='rod' else strip(1,.1,8,1); X=cen(m,m.X); rg=np.random.default_rng(3); m.X=m.X
    if case=='crush': v=np.stack([-3*X[:,0],.3*X[:,0]],-1)+X@JJ.T*2
    elif case=='turn': v=X@JJ.T*3+.3*np.stack([X[:,1]**2,X[:,0]],-1)
    else: v=X@JJ.T*1.5+np.stack([0*X[:,0],2*X[:,0]**2],-1)
    v=cen(m,v); law=Law(m,1.,K)
    for h in (.02,.08,.3):
        for seq in ('fixed','random','ratio4'):
            for nm,g,sc in (('mean',1/16,False),('mean',1/16,True),('mean',0,False),('mid',0,False),('end',0,False)):
                if sc and seq=='fixed': continue
                if seq!='fixed' and g==0: continue
                q=np.random.default_rng(7); R=Run(law,X,v,nm,g,scale=sc); E0=R.energy(); A=[E0]; B=[E0]; its=0; bad=0
                for k in range(80):
                    hh=h if seq=='fixed' else h*2**q.uniform(-1,1) if seq=='random' else h*(2. if k%2 else .5)
                    f0=R.fail
                    try: R.step(hh)
                    except Exception as e: bad=str(e)[:40]; break
                    if R.fail>f0: bad='not settled at %d'%k; break
                    A.append(R.energy()); B.append(A[-1]+R.store()); its=max(its,R.it)
                A=np.array(A)/E0; B=np.array(B)/E0
                out(case=case,K=K,h=h,seq=seq,rule=nm,g=g,scaled=sc,steps=len(A)-1,rise=np.diff(A).max() if len(A)>1 else None,rise_sum=np.diff(B).max() if len(B)>1 else None,E=A[-1],passes=its,bad=bad)
def joint(ratio,frame=0):
    m=strip(3,.3,12,1); X=cen(m,m.X); xc=X[m.E].mean(1)[:,0]; law=Law(m,np.where(abs(xc)<.5,1.,ratio),5.)
    th=np.clip(X[:,0]/.5,-1,1); vy=np.where(abs(X[:,0])<.5,X[:,0]**2,abs(X[:,0])-.25); a=.25
    v=cen(m,np.stack([-X[:,1]*th,vy],-1)*a+X@JJ.T*.3); L=m.X[:,0]<1e-9; Rr=m.X[:,0]>3-1e-9; T=20.
    def ang(x):
        x=x.reshape(-1,2); o=[]
        for s in (L,Rr):
            i=np.where(s)[0]; i=i[np.argsort(m.X[i,1])]; d=x[i[-1]]-x[i[0]]; o.append(np.arctan2(-d[0],d[1]))
        return o
    res={}
    for nm,g,ns in [('mean',0,640),('mean',0,320)]+[(r,gg,n) for n in (40,80,160) for r,gg in (('mean',1/16),('mean',0),('end',0))]:
        R=Run(law,X,v,nm,g,frame=bool(frame)); E0=R.energy(); L0=R.angmom(); H=[[0,0]]; E=[E0]; S=[E0]; its=0; bad=0
        for k in range(ns):
            try: R.step(T/ns)
            except Exception as e: bad=str(e)[:40]; break
            q=ang(R.x); H.append([q[0]+R.phi*frame,q[1]+R.phi*frame]); E.append(R.energy()); S.append(E[-1]+R.store()); its+=R.it
        H=np.unwrap(np.array(H),axis=0); rel=H[:,1]-H[:,0]; res[nm,g,ns]=rel; o=dict(joint=ratio,frame=frame,rule=nm,g=g,ns=ns,swing=abs(rel).max(),E=E[-1]/E0,rise=np.diff(E).max()/E0,rise_sum=np.diff(S).max()/E0,L=R.angmom()/L0-1,passes=its/ns,fail=R.fail,bad=bad)
        ref=res['mean',0,640]
        if len(rel)==ns+1: o['err']=abs(rel-ref[::640//ns]).max()/abs(ref).max()
        out(**o)
def spin(K,w,frame,mu=1.,turns=10):
    m=strip(1,.2,8,2); X=cen(m,m.X); law=Law(m,mu,K); v=X@JJ.T*w+cen(m,np.stack([0*X[:,0],X[:,0]**2],-1))*(.3 if mu==1. else 0); T=turns*2*np.pi/w; ref=None
    c=m.M@X.ravel(); s=m.M@(X@JJ.T).ravel()
    for nm,g,n in (('mean',0,240),('mean',0,120),('mean',1/16,120),('mean',1/16,60),('mean',1/16,30),('mean',1/16,20),('mean',0,60),('mean',0,30),('end',0,60)):
        if nm=='end' and frame: continue
        R=Run(law,X,v,nm,g,frame=bool(frame)); E0=R.energy(); L0=R.angmom(); a=[0]; its=0; bad=0; E=[E0]; S=[E0]
        for k in range(n*turns):
            try: R.step(T/(n*turns))
            except Exception as e: bad=str(e)[:40]; break
            a.append(np.arctan2(s@R.x,c@R.x)+R.phi*frame); its+=R.it; E.append(R.energy()); S.append(E[-1]+R.store())
        a=np.unwrap(a); 
        if ref is None: ref=a[-1]
        out(spin=w,K=K,mu=mu,frame=frame,rule=nm,g=g,n=n,angle=a[-1],spin_err=100*(a[-1]/ref-1),lag_deg=(a[-1]-ref)*180/np.pi,L=100*(R.angmom()/L0-1),E=E[-1]/E0,rise_sum=np.diff(S).max()/E0,rise=np.diff(E).max()/E0,passes=its/n/turns,fail=R.fail,bad=bad)
def swing(t,K):
    import scipy.linalg as la
    m=strip(1,t,int(round(1/t)),2) if t>.06 else strip(1,t,10,1); X=cen(m,m.X); A=lin(m,K).toarray(); w,U=la.eigh(A,m.M); i=3; om=np.sqrt(w[i]); law=Law(m,1.,K); T=2*np.pi/om
    for n in (23,46,92):
        for nm,g in (('mean',1/16),('mean',0),('end',0)):
            v=(U[:,i]/abs(U[:,i]).max()*om*1e-4).reshape(-1,2); R=Run(law,X,v,nm,g); E0=R.energy(); P=5
            for k in range(P*n): R.step(T/n,tol=1e-15)
            out(swing=t,K=K,n=n,rule=nm,g=g,amp_loss=100*(1-(R.energy()/E0)**(.5/P)))
def scalar():
    root=lambda q:abs(np.roots([.5+q,.5-2*q,q])).max()
    lmean=lambda a,b:1/a if a==b else np.log(b/a)/(b-a) if abs(b/a-1)>.1 else np.log1p((b-a)/a)/(b-a)
    def run(lst,g,h,meas,C,n,amp,seq=None,scaled=False,mass=1.):
        # W = l^2/2 - log l + P l, stiffness 2 at rest; meas 0: shape = l, 1: shape = l^2/2
        P=1/lst-lst; W=lambda l:l*l/2-np.log(l)+P*l; l=lst; v=amp*lst; de=dv=0.; E=[v*v/2]; W0=W(l); H=[]; ho=None; st=[E[0]]; rg=np.random.default_rng(5)
        for k in range(n):
            hh=h if seq is None else h*seq**rg.uniform(-1,1); r=hh/ho if scaled and ho else 1.; ho=hh
            Ck=2. if C=='fixed' else (1+1/l**2)/(l*l if meas else 1)
            def f(l1):
                lm=(l+l1)/2; s=lm if meas else 1.; e=s*(l1-l); D=((l1-l)/hh-v+g*dv*r)/(.5+g); return D/hh+lm-lmean(l,l1)+P+g*Ck*s*(e-r*de),D,e
            lo=l*1e-3; hi=l*10
            while f(lo)[0]>0: lo/=10
            while f(hi)[0]<0: hi*=2
            from scipy.optimize import brentq
            l1=brentq(lambda z:f(z)[0],lo,hi,xtol=1e-15,rtol=1e-14,maxiter=1000); _,dv,de=f(l1); v+=dv; l=l1; H.append(l-lst); E.append(v*v/2+W(l)-W0); st.append(E[-1]+g/2*(dv*dv+Ck*de*de))
        return np.array(H),np.array(E),np.array(st)
    for lst in (1.,.8,.6,.5,.4,.3,.2,1.5,2.,3.):
        for meas in (0,1):
            q=(1+1/lst**2)/2/(lst**2 if meas else 1); r={}
            for C in ('fixed','reread'):
                H,E,S=run(lst,1/16,1e3,meas,C,60,1e-6); a=np.maximum.reduceat(abs(H),range(0,60,6)); i=np.where(a>1e-6*a[0])[0]; i=i[i>0]; r[C]=float((a[i[-1]]/a[i[0]])**(1/6/max(i[-1]-i[0],1))) if len(i)>1 else None
            out(scalar='ringing',l=lst,meas=meas,q=q,root=root(1/16/q),**r)
    for g in (1/16,.03,.2):
        for C in ('fixed','reread'):
            for seq,sc in ((None,False),(2.,False),(2.,True),(8.,False),(8.,True)):
                m=[]; d=[]
                for lst in (1.,.3):
                    for h in (.03,.3,3.):
                        for amp in (.5,5.):
                            H,E,S=run(lst,g,h,1,C,300,amp,seq,sc); m.append(np.diff(S).max()/E[0]); d.append(np.diff(E).max()/E[0])
                out(scalar='energy',g=g,C=C,steps=seq,scaled=sc,rise_sum=max(m),rise=max(d))
    # largest growth over all alternating step patterns, linear wave, scaled and unscaled last change
    for r in (1.5,2,3,4,6,10):
        for sc in (0,1):
            b=0
            for p in range(1,7):
                for q in range(1,7):
                    for th in 10.**np.arange(-2,4.1,.1):
                        A=np.eye(3,dtype=complex); hs=[1.*r**i for i in range(p)]+[r**p*r**(-p*j/q) for j in range(q)]; ho=hs[-1]
                        for hh in hs:
                            # state (u, last change)
                            x=1j*th*hh; s=hh/ho if sc else 1.; ho=hh; M=np.array([[1-x*0,0],[0,0]],complex); D=1+x*(.5+1/16); M=np.array([[1-x/D,x*s/16/D],[-x/D,x*s/16/D]]); A2=M if A.shape[0]==3 else M@A; A=A2
                        b=max(b,abs(np.linalg.eigvals(A)).max())
            out(scalar='patterns',ratio=r,scaled=sc,growth=b)
def squash(K):
    """block held squashed or stretched by end loads: decay a step of its unresolved ringing"""
    import scipy.linalg as la
    rt=lambda q:abs(np.roots([.5+q,.5-2*q,q])).max()
    m=strip(1,1,2,2); m.X=m.X; X=cen(m,m.X); law=Law(m,1.,K); f=np.zeros(2*m.n); rg=np.random.default_rng(0)
    for s in (0,1):
        e=np.where(abs(m.X[:,0]-s)<1e-9)[0]; e=e[np.argsort(m.X[e,1])]
        for a in range(0,len(e)-2,2):
            for k,w in zip(range(3),(1,4,1)): f[2*e[a+k]]+=(2*s-1)*w/12
    x=X.ravel().copy(); z=(0.*m.w[...,None,None]*I2,0*m.w); i0=[0,1]; e=np.where(abs(m.X-[1,0]).sum(1)<1e-9)[0][0]; o0=np.where(abs(m.X).sum(1)<1e-9)[0][0]; fix=[2*o0,2*o0+1,2*e+1]; fr=np.setdiff1d(np.arange(2*m.n),fix)
    for P in (0,-.5,-1,-2,-3,-5,-8,.5,1,2,3):
        if P==.5: x=X.ravel().copy()
        ok=True; P0=0 if P in (0,.5) else Pl
        for c in np.linspace(P0,P,9)[1:]:
            for it in range(40):
                o=law.force(x,0*x,z,0,'end'); u=np.zeros_like(x); u[fr]=np.linalg.solve(o[2][np.ix_(fr,fr)],-(o[0]-c*f)[fr]); al=1.
                while al>1e-6 and law.force(x,al*u,z,0,'end',False) is None: al/=2
                x=x+min(al,.1/max(abs(u).max(),.1))*u
                if abs(u).max()<1e-11: break
            else: ok=False
        Pl=P
        if not ok: out(squash=P,K=K,bad=1); break
        T0=law.force(x,0*x,z,0,'mean')[2]; Kt=2*T0; C=law.force(x,0*x,z,1.,'mean')[2]-T0; Kt=(Kt+Kt.T)/2; C=(C+C.T)/2
        w,U=la.eigh(Kt); U=U[:,abs(w)>1e-6*w.max()]; low=(w<-1e-6*w.max()).sum(); q=la.eigvals(U.T@Kt@U,U.T@C@U); q=q.real
        # linear two-step recursion at infinite stiffness, run for 40 steps from a random jolt
        A=U.T@Kt@U; B=U.T@C@U/16; n=len(A); a0=rg.standard_normal(n); a1=a0*0+rg.standard_normal(n); S=la.lu_factor(A/2+B); H=[]
        for k in range(200):
            a2=la.lu_solve(S,-(A/2-2*B)@a1-B@a0); a0,a1=a1,a2; H.append(np.sqrt(abs(a2@C[:0,:0].sum()*0+a2@B@a2)) if False else np.linalg.norm(a2))
        lx=x.reshape(-1,2)[e]-x.reshape(-1,2)[o0]
        out(squash=P,K=K,length=np.hypot(*lx),negative=int(low),qmin=q.min(),qmax=q.max(),root=max(rt(1/16/max(v,1e-9)) for v in q if v>0),left20=H[19]/H[0],late=(H[199]/H[99])**.01 if H[99]>0 else 0)
if __name__=='__main__':
    a=[float(z) if z[0] in '0123456789.' else z for z in sys.argv[2:]]; globals()[sys.argv[1]](*a)
