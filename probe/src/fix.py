"""Fixed grid, level box moving along x; volume rows on cut pieces. Arms: P row per piece, H joined sets changed hard,
R two joined sets, weighted, each with its own old flow, changed at weight 0.  usage: fix.py arm steps h travel [L]"""
import sys, numpy as np, scipy.linalg as sl
X,Y=9.,6.; W,H=2.4,2.4; CX0,CY=3.31,2.9; RHO=100.; NG=7
gx,gw=np.polynomial.legendre.leggauss(NG)
def seg(b):
    a=[];w=[]
    for l,r in zip(b[:-1],b[1:]):
        a.append((l+r)/2+(r-l)/2*gx); w.append((r-l)/2*gw)
    return a,w
def q1d(x,n,h):
    # Q2 lattice functions, values and slopes, dense over 2n+1 nodes
    i=np.clip((x/h).astype(int),0,n-1); s=x/h-i
    V=np.zeros((len(x),2*n+1)); D=V.copy(); r=np.arange(len(x))
    for k,(v,d) in enumerate([((1-s)*(1-2*s),4*s-3),(4*s*(1-s),4-8*s),(s*(2*s-1),4*s-1)]):
        V[r,2*i+k]=v; D[r,2*i+k]=d/h
    return V,D
def wt(x,y,cx):
    a=((x-cx)**2-(W/2)**2)/W; b=((y-CY)**2-(H/2)**2)/H; ax=2*(x-cx)/W; by=2*(y-CY)/H
    r=np.sqrt(a*a+b*b)+1e-300; g=a+b+r; gxx=ax*(1+a/r); gy=by*(1+b/r)
    f=1/(1+g); return g*f,gxx*f*f,gy*f*f
def ext(x,y,w,wx,wy):
    R=x*(X-x)*y*(Y-y)/40; Rx=(X-2*x)*y*(Y-y)/40; Ry=x*(X-x)*(Y-2*y)/40
    s=R+w; return R/s,(Rx*s-R*(Rx+wx))/s**2,(Ry*s-R*(Ry+wy))/s**2
def wm(x,y,cx):
    """matrix weight, 1 - n n^T/(g(1+g)+n^2) times g/(1+g): tangent part like g, normal part like g^2; and its slopes"""
    a=((x-cx)**2-(W/2)**2)/W; b=((y-CY)**2-(H/2)**2)/H; ax=2*(x-cx)/W; by=2*(y-CY)/H; r=np.sqrt(a*a+b*b)+1e-300
    g=a+b+r; n=[ax*(1+a/r),by*(1+b/r)]
    G=[[2/W*(1+a/r)+ax**2*b*b/r**3,-ax*by*a*b/r**3],[-ax*by*a*b/r**3,2/H*(1+b/r)+by**2*a*a/r**3]]
    D=g*(1+g)+n[0]**2+n[1]**2; c=g/(1+g); O={}
    for i in range(2):
        for j in range(i,2):
            m=(i==j)-n[i]*n[j]/D; O[i,j,0]=c*m
            for k in range(2):
                dD=(1+2*g)*n[k]+2*(n[0]*G[0][k]+n[1]*G[1][k]); dc=n[k]/(1+g)**2
                O[i,j,k+1]=dc*m-c*((G[i][k]*n[j]+n[i]*G[j][k])/D-n[i]*n[j]*dD/D**2)
    for k in range(3): O[1,0,k]=O[0,1,k]
    R=x*(X-x)*y*(Y-y)/40; Rx=(X-2*x)*y*(Y-y)/40; Ry=x*(X-x)*(Y-2*y)/40; q=.25*g*g; s=R+q
    return O,(R/s,(Rx*s-R*(Rx+.5*g*n[0]))/s**2,(Ry*s-R*(Ry+.5*g*n[1]))/s**2)
class Pose:
    def __init__(S,cx,h,join=None,Q=0):
        S.Q=Q
        S.cx=cx;S.h=h;S.nx,S.ny=round(X/h),round(Y/h); S.C=agg(join,cx,h) if join is not None else None
        bx=np.unique(np.r_[np.arange(S.nx+1)*h,cx-W/2,cx+W/2]); by=np.unique(np.r_[np.arange(S.ny+1)*h,CY-H/2,CY+H/2])
        x,wx=seg(bx); y,wy=seg(by); P=[];w=[];c=[]
        for i in range(len(bx)-1):
            mx=(bx[i]+bx[i+1])/2
            for j in range(len(by)-1):
                my=(by[j]+by[j+1])/2
                if abs(mx-cx)<W/2 and abs(my-CY)<H/2: continue
                A,B=np.meshgrid(x[i],y[j],indexing='ij'); P.append(np.c_[A.ravel(),B.ravel()]); w.append(np.outer(wx[i],wy[j]).ravel())
                c.append(np.full(NG*NG,int(mx/h)*S.ny+int(my/h)))
        S.p=np.vstack(P);S.w=np.concatenate(w);S.c=np.concatenate(c)
        u,ux,uy,v,vx,vy=S.fun(S.p)
        d=np.sqrt(S.w@(u**2+v**2)); d[-1]=1; k=S.keep=d>1e-13; S.d=d; S.n=k.sum()-1
        u,ux,uy,v,vx,vy=(z[:,k]/d[k] for z in(u,ux,uy,v,vx,vy)); S.u,S.v,S.dv=u,v,ux+vy
        q=np.sqrt(S.w)[:,None]; a=q*u;b=q*v; S.M=a.T@a+b.T@b
        g=[2**.5*q*ux,2**.5*q*vy,q*(uy+vx)]; S.K=sum(t.T@t for t in g)
    def fun(S,p):
        A,Ad=q1d(p[:,0],S.nx,S.h);B,Bd=q1d(p[:,1],S.ny,S.h); A,Ad,B,Bd=(z[:,1:-1] for z in(A,Ad,B,Bd))
        N=(A[:,:,None]*B[:,None]).reshape(len(p),-1);Nx=(Ad[:,:,None]*B[:,None]).reshape(len(p),-1);Ny=(A[:,:,None]*Bd[:,None]).reshape(len(p),-1)
        if S.C is not None: N,Nx,Ny=N@S.C,Nx@S.C,Ny@S.C
        x,y=p.T; o=np.zeros_like(N); z=np.zeros((len(p),1)); c=lambda t:t[:,None]
        if S.Q:
            O,(e,ex,ey)=wm(x,y,S.cx); f=lambda i,j,k:c(O[i,j,k]); T=[]
            for i in range(2):
                T+=[np.hstack([f(i,0,0)*N,f(i,1,0)*N]),np.hstack([f(i,0,0)*Nx+f(i,0,1)*N,f(i,1,0)*Nx+f(i,1,1)*N]),np.hstack([f(i,0,0)*Ny+f(i,0,2)*N,f(i,1,0)*Ny+f(i,1,2)*N])]
        else:
            w,wx,wy=wt(x,y,S.cx); e,ex,ey=ext(x,y,w,wx,wy); A=[c(w)*N,c(w)*Nx+c(wx)*N,c(w)*Ny+c(wy)*N]
            T=[np.hstack([t,o]) for t in A]+[np.hstack([o,t]) for t in A]
        return [np.hstack([t,l]) for t,l in zip(T,[c(e),c(ex),c(ey),z,z,z])]
    def field(S,c,p):
        """flow at points p, rigid speed in the body"""
        f=S.fun(p); k=S.keep; u=f[0][:,k]/S.d[k]@c; v=f[3][:,k]/S.d[k]@c
        ins=(abs(p[:,0]-S.cx)<W/2)&(abs(p[:,1]-CY)<H/2); u[ins]=c[-1];v[ins]=0; return u,v
    def rows(S,join):
        g=S.c.copy()
        for a,b in join.items(): g[S.c==a]=b
        B=[]
        for m in np.unique(g):
            s=g==m; p=S.p[s]; w=S.w[s]; lo,hi=p.min(0),p.max(0); t=2*(p-lo)/(hi-lo+1e-300)-1
            Q=np.c_[np.ones(len(w)),t]*w[:,None]/w.sum(); r=Q.T@S.dv[s]; B+=list(r if m else r[1:])
        return np.array(B)
def agg(J,cx,h):
    """matrix free nodes -> all inner nodes: nodes seen only by dying cells take the polynomial of the cell they are joined to"""
    nx,ny=round(X/h),round(Y/h); mx,my=2*nx+1,2*ny+1; good=np.zeros((mx,my),bool); C=np.eye(mx*my)
    allj=set(J)
    for i in range(nx):
        for j in range(ny):
            dry=i*h>=cx-W/2 and (i+1)*h<=cx+W/2 and j*h>=CY-H/2 and (j+1)*h<=CY+H/2
            if i*ny+j not in allj and not dry: good[2*i:2*i+3,2*j:2*j+3]=1
    l=lambda s:((1-s)*(1-2*s),4*s*(1-s),s*(2*s-1)); drop=[]
    for a,b in J.items():
        i,j=divmod(a,ny); ib,jb=divmod(b,ny)
        for p in range(2*i,2*i+3):
            for q in range(2*j,2*j+3):
                if good[p,q]: continue
                r=p*my+q; C[r]=0; X1=l((p-2*ib)/2);Y1=l((q-2*jb)/2)
                for u in range(3):
                    for v in range(3): C[r,(2*ib+u)*my+2*jb+v]=X1[u]*Y1[v]
                if r not in drop: drop.append(r)
    inn=np.array([p*my+q for p in range(1,mx-1) for q in range(1,my-1)]); col=np.array([r for r in inn if r not in drop])
    return C[np.ix_(inn,col)]
def joins(q0,q1,h):
    """cells that die or are born while the body's middle runs over [q0,q1]: joined to the next cell away from the body"""
    ny=round(Y/h); J={}
    rows=[j for j in range(ny) if j*h>=CY-H/2-1e-12 and (j+1)*h<=CY+H/2+1e-12]
    for i in range(round(X/h)):
        # wet width of cell i in x on each side
        def cov(q): return i*h>=q-W/2-1e-12 and (i+1)*h<=q+W/2+1e-12
        lo=i*h>=q0-W/2-1e-12 and (i+1)*h<=q0+W/2+1e-12; hi=cov(q1)
        ever=max(q0,(i+1)*h-W/2)<=min(q1,i*h+W/2)+1e-12
        if ever and not(lo and hi):
            step=1 if (i+.5)*h>(q0+q1)/2 else -1
            for j in rows: J[i*ny+j]=(i+step)*ny+j
    return J
def solve(P,B,a,uo,vo):
    n=P.n; A=a*P.M+P.K; r=a*((P.u*P.w[:,None]).T@uo+(P.v*P.w[:,None]).T@vo)
    U=1.; s=1/np.sqrt(np.diag(A)[:n]); Ai=A[:n,:n]*s[:,None]*s; Bi=B[:,:n]*s; bn=np.linalg.norm(Bi,axis=1); Bi/=bn[:,None]
    f=(r[:n]-A[:n,n]*U)*s; g=-B[:,n]*U/bn
    # exact rows by pseudo-inverse in the energy inner product
    C=sl.cholesky(Ai+1e-13*np.eye(n),lower=True); G=sl.solve_triangular(C,Bi.T,lower=True).T; ff=sl.solve_triangular(C,f,lower=True)
    lam=sl.lstsq(G@G.T,G@ff-g,cond=1e-12)[0]; y=ff-G.T@lam; c=sl.solve_triangular(C,y,lower=True,trans=1)*s
    cc=np.r_[c,U]; F=A[n]@cc-r[n]+(B[:,n]/bn)@lam
    miss=abs(Bi@(c/s)-g).max()
    return cc,F,miss
S3=lambda x:np.where(x<=0,0,np.where(x>=1,1,x*x*(3-2*x)))
def run(arm,N,h,T,L=.5,off=.13):
    Q='q' in arm; arm=arm[0]
    dt=1/N; a=RHO/dt; out=[]; mem={}   # mem[key]=(pose,coef)
    prev=None
    for k in range(int(T*N)+1):
        q=CX0+k*dt; P=Pose(q,h,None,Q) if arm in 'PHR' else None
        if arm=='P': sets=[('P',1.,{})]
        else:
            z=(q-CX0+off)/L; m=int(np.floor(z)); x=z-m           # set m centred at m, set m+1 at m+1, in units of L... life 2L
            c=lambda m:CX0-off+m*L
            if arm in 'HG': m0=int(np.floor(z+.5)); sets=[(m0,1.,joins(c(m0)-L/2,c(m0)+L/2,h))]
            else: sets=[(m,float(1-S3(x)),joins(c(m)-L,c(m)+L,h)),(m+1,float(S3(x)),joins(c(m+1)-L,c(m+1)+L,h))]
        new={}; F=0; E=[];ms=0; fs=[]; nr=[]
        for key,t,J in sets:
            if arm in 'GS': P=Pose(q,h,J,Q)
            old=mem.get(key) or prev
            if old is None: uo=vo=np.zeros(len(P.w)); st=0
            else: uo,vo=old[0].field(old[1],P.p)
            aa=a if old is not None else 1e-9   # start from the steady flow
            B=P.rows(J); cc,f,mi=solve(P,B,aa,uo,vo); new[key]=(P,cc); F+=t*f; ms=max(ms,mi); fs.append(f); nr.append(len(B)); E.append(RHO/2*cc@P.M@cc)
        mem=new; w=[s[1] for s in sets]; prev=new[sets[int(np.argmax(w))][0]]
        Km=sum(x*y for x,y in zip(w,E)); pay=0
        out.append((q-CX0,F,Km,ms,sum(nr),w[-1],E[-1]-E[0]))
        P.dv=None if False else P.dv
    return np.array(out)
if __name__=='__main__':
    arm,N,h,T,L,off=sys.argv[1],int(sys.argv[2]),*[float(x) for x in sys.argv[3:7]]
    o=run(arm,N,h,T,L,off); q,F=o[:,0],o[:,1]; s=q>.25; q=q[s];F=F[s]; m=abs(F.mean()); d2=0*F; d2[1:-1]=50*abs(F[2:]-2*F[1:-1]+F[:-2])/m
    k=np.arange(-9,20); E={'front':h*k-CX0-W/2+0,'back':h*k-CX0+W/2,'set change':(k+.5)*L-off}
    E['front']=np.arange(3,20)*h-CX0-W/2; E['back']=np.arange(0,20)*h-CX0+W/2
    near=lambda e:np.min([abs(q-x) for x in e],axis=0)<.03*h; allm=near(np.concatenate(list(E.values())))
    print('KICK %s N %d h %g L %g off %g | mean %.3f max %.1f min %.1f |'%(arm,N,h,L,off,F.mean(),F.max(),F.min()),' '.join('%s %.4f'%(n,d2[near(e)].max()) for n,e in E.items()),'elsewhere %.4f | pair dE/E %.1e miss %.0e'%(d2[~allm].max(),abs(o[:,6]/o[:,2]).max(),o[:,3].max()))
    print('CURVE',' '.join('%.2f'%f for f in o[::max(1,N//32),1]))
