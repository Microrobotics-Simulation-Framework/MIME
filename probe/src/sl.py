"""Plane soft solid: 7-node triangles with three volume numbers, and two-step damped energy steps."""
import numpy as np
I2=np.eye(2); JJ=np.array([[0.,-1.],[1.,0.]])
def shp(l1,l2,l3):
    b=l1*l2*l3
    N=np.stack([l1*(2*l1-1)+3*b,l2*(2*l2-1)+3*b,l3*(2*l3-1)+3*b,4*l1*l2-12*b,4*l2*l3-12*b,4*l3*l1-12*b,27*b],-1)
    db=np.stack([l2*l3,l1*l3,l1*l2],-1); z=0*l1
    d=[np.stack([4*l1-1,z,z],-1)+3*db,np.stack([z,4*l2-1,z],-1)+3*db,np.stack([z,z,4*l3-1],-1)+3*db,
       np.stack([4*l2,4*l1,z],-1)-12*db,np.stack([z,4*l3,4*l2],-1)-12*db,np.stack([4*l3,z,4*l1],-1)-12*db,27*db]
    D=np.stack(d,-2)                       # q,a,3
    return N,np.stack([D[...,1]-D[...,0],D[...,2]-D[...,0]],-1)
def rule7():
    L=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3]); return L,np.array([1/20]*3+[2/15]*3+[9/20])/2
def rulehi(n=6):
    x,w=np.polynomial.legendre.leggauss(n); x=(x+1)/2; w=w/2
    a,b=np.meshgrid(x,x,indexing='ij'); wa,wb=np.meshgrid(w,w,indexing='ij')
    s=a.ravel(); t=(b*(1-a)).ravel(); return np.stack([1-s-t,s,t],-1),(wa*wb*(1-a)).ravel()
class Mesh:
    def __init__(s,V,T,map=None,mass=True):
        """corner places V, triangles T; map bends all nodes."""
        P=[tuple(np.round(v,12)) for v in V]; ix={}; X=[]
        def nd(p):
            k=tuple(np.round(p,10)+0.)
            if k not in ix: ix[k]=len(X); X.append(p)
            return ix[k]
        E=[]
        for t in T:
            a,b,c=(np.array(V[i],float) for i in t)
            if np.cross(np.r_[b-a,0],np.r_[c-a,0])[2]<0: b,c=c,b
            E.append([nd(p) for p in (a,b,c,(a+b)/2,(b+c)/2,(c+a)/2,(a+b+c)/3)])
        s.X=np.array(X); s.E=np.array(E); s.n=len(X)
        if map is not None: s.X=map(s.X)
        s.setup(mass)
    def setup(s,mass=True):
        L,w=rule7(); N,D=shp(*L.T); Xe=s.X[s.E]
        G=np.einsum('eai,qaj->eqij',Xe,D); dt=np.linalg.det(G); assert dt.min()>0
        s.B=np.einsum('qaj,eqji->eqai',D,np.linalg.inv(G)); s.w=w*dt
        A=np.einsum('eq,qi,qj->eij',s.w,L,L); s.Pi=np.einsum('qi,eij,rj,er->eqr',L,np.linalg.inv(A),L,s.w)
        s.dof=(2*s.E[:,:,None]+np.arange(2)).reshape(len(s.E),14)
        if not mass: return
        L,w=rulehi(); N,D=shp(*L.T); G=np.einsum('eai,qaj->eqij',Xe,D); W=w*np.linalg.det(G)
        me=np.einsum('eq,qa,qb->eab',W,N,N); s.M1=np.zeros((s.n,s.n))
        np.add.at(s.M1,(s.E[:,:,None],s.E[:,None,:]),me); s.M=np.kron(s.M1,I2)
    def F(s,x): return np.einsum('eai,eqaj->eqij',x.reshape(-1,2)[s.E],s.B)
def cof(F): return np.stack([np.stack([F[...,1,1],-F[...,1,0]],-1),np.stack([-F[...,0,1],F[...,0,0]],-1)],-2)
CO=np.zeros((2,2,2,2)); CO[0,0,1,1]=1; CO[0,1,1,0]=-1; CO[1,0,0,1]=-1; CO[1,1,0,0]=1
def det(F): return F[...,0,0]*F[...,1,1]-F[...,0,1]*F[...,1,0]
def lnm(a,b):
    """mean of 1/J between a and b, and slope with b"""
    t=(b-a)/a; sm=abs(t)<1e-4; ts=np.where(sm,1.,t)
    m=np.where(sm,1-t/2+t*t/3-t**3/4,np.log1p(np.where(sm,0,t))/ts)
    dm=np.where(sm,-.5+2*t/3-.75*t*t,(1/(1+t)-m)/ts); return m/a,dm/a/a
class Law:
    def __init__(s,m,mu,K): s.m=m; s.mu=np.broadcast_to(np.asarray(mu,float).reshape(-1,1),m.w.shape); s.K=K*s.mu
    def energy(s,x):
        F=s.m.F(x); J=det(F); Jb=np.einsum('eqr,er->eq',s.m.Pi,J-1); C=(F**2).sum((-1,-2))
        if J.min()<=0: return np.inf
        return (s.m.w*(s.mu*((C-2)/2-np.log(J))+s.K*Jb**2/2)).sum()
    def store(s,mem,g): return g/2*(s.m.w*(2*s.mu*(mem[0]**2).sum((-1,-2))+s.K*mem[1]**2)).sum()
    def force(s,x0,d,mem,g,rule,tan=True,Cq=None):
        """rule: mean (exact mean slope + g term), mid (slope at the mean place), end"""
        m=s.m; w=m.w; mu=s.mu; K=s.K; F0=m.F(x0); dF=m.F(d); F1=F0+dF; J0=det(F0); J1=J0+(cof(F0+dF/2)*dF).sum((-1,-2))
        if J1.min()<=0: return None
        c1=.5
        if rule=='end': Fm=F1; c1=1.
        else: Fm=F0+dF/2
        cm=cof(Fm); cf1=cof(F1)
        if rule=='mean': a,da=lnm(J0,J1); p=-a; dp=-da; cd=cf1; Jv=(J0-1+J1-1)/2; kv=.5+g
        else: Jv=det(Fm)-1; p=-1/(1+Jv); dp=c1/(1+Jv)**2; cd=cm; kv=c1+g
        dE=np.einsum('eqki,eqkj->eqij',F0+dF/2,dF); dE=(dE+dE.swapaxes(-1,-2))/2
        dJ=np.einsum('eqr,er->eq',m.Pi,J1-J0); D=dE-mem[0]; DJ=dJ-mem[1]
        pb=K*(np.einsum('eqr,er->eq',m.Pi,Jv)+g*DJ); pt=mu*p+np.einsum('eqr,er->eq',m.Pi,pb)
        S=2*g*mu[...,None,None]*D
        P=mu[...,None,None]*Fm+np.einsum('eqik,eqkj->eqij',Fm,S)+pt[...,None,None]*cm
        f=np.zeros(2*m.n); np.add.at(f,m.dof,np.einsum('eq,eqij,eqaj->eai',w,P,m.B).reshape(-1,14))
        if not tan: return f,(dE,dJ)
        A=c1*mu[...,None,None,None,None]*np.einsum('ik,jl->ijkl',I2,I2)+c1*np.einsum('ik,eqlj->eqijkl',I2,S)
        A=A+c1*pt[...,None,None,None,None]*CO+(mu*dp)[...,None,None,None,None]*np.einsum('eqij,eqkl->eqijkl',cm,cd)
        if g: A=A+g*mu[...,None,None,None,None]*(np.einsum('eqil,eqkj->eqijkl',Fm,F1)+np.einsum('eqim,eqkm,jl->eqijkl',Fm,F1,I2))
        ke=np.einsum('eq,eqijkl,eqaj,eqbl->eaibk',w,A,m.B,m.B,optimize=True).reshape(-1,14,14)
        b=np.einsum('eqij,eqaj->eqai',cm,m.B).reshape(len(w),7,14); b1=np.einsum('eqij,eqaj->eqai',cd,m.B).reshape(len(w),7,14)
        if rule=='mean' or g==0:
            # w_q Pi_qr K_r Pi_rs acts between volume rows
            H=np.einsum('eq,eqr,er,ers->eqs',w,m.Pi,K*kv,m.Pi); ke=ke+np.einsum('eqi,eqs,esj->eij',b,H,b1,optimize=True)
        if tan=='ke': return f,ke
        T=np.zeros((2*m.n,2*m.n)); np.add.at(T,(m.dof[:,:,None],m.dof[:,None,:]),ke); return f,(dE,dJ),T
class Run:
    """state of node places x and rates v; frame=True: turning mean frame, angular momentum kept apart."""
    def __init__(s,law,x,v,rule='mean',g=1/16,frame=False,scale=False):
        s.l=law; s.m=law.m; s.x=x.ravel().copy(); s.v=v.ravel().copy(); s.rule=rule; s.g=g; s.frame=frame; s.scale=scale; s.h0=None
        z=law.m.w; s.mem=(np.zeros(z.shape+(2,2)),np.zeros(z.shape)); s.dv=0*s.x; s.phi=0.; s.first=True; s.fail=0
        M=s.m.M; s.lu=None
        if frame:
            r=s.rot(s.x); I=s.x@M@s.x; s.L=r@M@s.v; s.v=s.v-r*(s.L/I)
    def rot(s,x): return (x.reshape(-1,2)@JJ.T).ravel()
    def energy(s):
        M=s.m.M; T=s.v@M@s.v/2
        if s.frame: T+=s.L**2/2/(s.x@M@s.x)
        return T+s.l.energy(s.x)
    def store(s): return s.g/2*(s.dv@s.m.M@s.dv)+s.l.store(s.mem,s.g)
    def angmom(s): return s.L if s.frame else s.rot(s.x)@s.m.M@s.v
    def cor(s,h):
        M=s.m.M; x=s.x; I=x@M@x; a=h*s.L/I        # b1-b0=-a P J (b0+b1), a=half-step 2 w h/2 /... (2w * h/2 /2 *2)
        q=s.rot(x); PJ=lambda b: s.rot(b)-q*((x@M@b)/I)
        a=a/2; rhs=s.v-a*PJ(s.v); A=lambda b:b+a*PJ(b)
        iv=lambda r:(r-a*s.rot(r))/(1+a*a)          # (1+aJ)^-1
        y=iv(rhs); z=iv(q); Mx=M@x; k=(Mx@y)/(1-a*(Mx@z)/I); s.v=y+z*(a*k/I)
    def step(s,h,tol=1e-12,maxit=30):
        M=s.m.M; g=s.g; r=1.
        if s.scale and s.h0: r=h/s.h0
        mem=(s.mem[0]*r,s.mem[1]*r); dvo=s.dv*r; s.h0=h
        if s.frame: s.phi+=0; s.cor(h)
        c=1. if s.rule=='end' else .5+g; I0=s.x@M@s.x; d=h*s.v; lam=0.
        # a start that keeps the area positive
        al=1.
        while s.l.force(s.x,al*d,mem,g,s.rule,False) is None: al/=2
        d=al*d; last=np.inf; best=None
        def res(d,lam,tan=True):
            o=s.l.force(s.x,d,mem,g,s.rule,tan)
            if o is None: return None
            dv=(d/h-s.v+g*dvo)/c; R=M@dv/h+o[0]; ex=None
            if s.frame:
                xm=s.x+d/2; x1=s.x+d; I1=x1@M@x1; Mx=M@xm; R=R-s.L**2*Mx/(I0*I1)+lam*(M@s.rot(xm)); ex=(xm,x1,I1,Mx)
            return R,dv,o,ex
        for it in range(maxit):
            R,dv,o,ex=res(d,lam); T=o[2]+M/(c*h*h)
            if s.frame:
                xm,x1,I1,Mx=ex; q=M@s.rot(xm); n=len(d); k=s.L**2/(I0*I1); RT=np.kron(np.eye(s.m.n),JJ)
                T=T-k/2*M+2*k/I1*np.outer(Mx,M@x1)+lam/2*M@RT
                cn=q@d; A=np.zeros((n+1,n+1)); A[:n,:n]=T; A[:n,n]=q; A[n,:n]=q-0.5*(M@s.rot(d))
                sc=T.diagonal().max(); A[:n,n]*=1; u=np.linalg.solve(A,-np.r_[R,cn]); u,dl=u[:n],u[n]
            else: u=np.linalg.solve(T,-R); dl=0.
            nr=abs(u).max(); al=1.
            while al>1e-9 and s.l.force(s.x,d+al*u,mem,g,s.rule,False) is None: al/=2
            d=d+al*u; lam+=al*dl; s.it=it+1
            if al==1 and (nr<tol or (nr<1e-8 and nr>.3*last)): break
            last=nr
        else: s.fail+=1
        R,dv,o,ex=res(d,lam,False)
        x1=s.x+d
        if s.frame:
            s.phi+=h*s.L/2*(1/I0+1/(x1@M@x1))
        s.x=x1; s.v=s.v+dv; s.dv=dv; s.mem=o[1]
        if s.frame:
            q=s.rot(s.x); s.v=s.v-q*((q@M@s.v)/(q@M@q)); s.cor(h)
def strip(L,t,nx,ny,shear=0.,jit=0.,seed=0,flip=True,map=None,x0=0.,mass=True):
    rg=np.random.default_rng(seed); V=np.zeros((nx+1,ny+1,2))
    for i in range(nx+1):
        for j in range(ny+1): V[i,j]=[x0+L*i/nx,t*(j/ny-.5)]
    if nx>1:
        V[1:-1,:,0]+=shear*(np.linspace(-.5,.5,ny+1))*t+jit*L/nx*(rg.random((nx-1,ny+1))*2-1)
    if ny>1: V[:,1:-1,1]+=jit*t/ny*(rg.random((nx+1,ny-1))*2-1)
    id=lambda i,j:i*(ny+1)+j; T=[]
    for i in range(nx):
        for j in range(ny):
            a,b,c,d=id(i,j),id(i+1,j),id(i+1,j+1),id(i,j+1)
            T+= [(a,b,c),(a,c,d)] if (not flip or (i+j)%2==0) else [(a,b,d),(b,c,d)]
    return Mesh(V.reshape(-1,2),T,map,mass)
