"""rigid disc in a room 8 x 6: Z = stream function lists on overlapping cells everywhere; H = those lists only in cells the disc's surface cuts and their ring, plus nodal velocities with volume rows on whole cells elsewhere; N = nodal velocities with a weight everywhere, rows on whole cells only (control)"""
import sys, json, time, numpy as np, scipy.linalg as sl
from fa import J, lin, quad, disc
R0=1.; LX,LY=8,6
def beta(t):
    a=abs(t); return np.where(a<.5,.75-t*t,np.where(a<1.5,.5*(1.5-a)**2,0.)),np.where(a<.5,-2*t,np.where(a<1.5,-np.sign(t)*(1.5-a),0.)),np.where(a<.5,-2.,np.where(a<1.5,1.,0.))
def q2(t): return np.stack([2*(t-.5)*(t-1),4*t*(1-t),2*t*(t-.5)],1),np.stack([4*t-3,4-8*t,4*t-1],1)
PW=[(0,2),(2,2),(1,0),(3,0)]                       # power of 1/gap, degree
TM=[(k,p,q) for k,d in PW for p in range(d+1) for q in range(d+1-p)]
class Sp:
    def __init__(s,form,m,c,ng=9,ngc=16):
        ring=int(form[1:] or 1); form=form[0]; s.form=form; s.m=m; s.h=1/m; s.c=c; s.nx,s.ny=LX*m,LY*m; h=s.h; n=8*m; g=(c[1]-R0)/8; x=c[0]/8; q=np.sqrt(.25*g)*.7; xl=[x]
        while q<1/n: xl+=[x-q,x+q]; q*=2
        Q=quad(n,[disc(c[0]/8,c[1]/8,R0/8)],ng,ngc,xl=xl,yl=[c[1]/8])[0]; Q=Q[Q[:,1]<LY/8]; s.X=Q[:,:2]*8; s.W=Q[:,2]*64
        i,j=np.meshgrid(np.arange(s.nx),np.arange(s.ny),indexing="ij"); x0,y0=i*h,j*h; nr=np.hypot(np.clip(c[0],x0,x0+h)-c[0],np.clip(c[1],y0,y0+h)-c[1]); fr=np.hypot(np.maximum(abs(x0-c[0]),abs(x0+h-c[0])),np.maximum(abs(y0-c[1]),abs(y0+h-c[1])))
        s.cut=(nr<R0)&(fr>R0); s.sol=fr<=R0
        rr=range(-ring,ring+1); near=np.zeros_like(s.cut); [near.__ior__(np.roll(np.pad(s.cut,ring),(a,b),(0,1))[ring:-ring,ring:-ring]) for a in rr for b in rr]
        s.zc=np.ones_like(near) if form=="Z" else near if form=="H" else np.zeros_like(near); s.zi=-np.ones(s.zc.shape,int); s.zi[s.zc]=np.arange(s.zc.sum()); s.nz=int(s.zc.sum())*len(TM)
        nd=np.zeros((2*s.nx+1,2*s.ny+1),bool)
        if form!="Z":
            nd[1:-1,1:-1]=True; rr1=range(-ring+1,ring); far=np.zeros_like(s.cut); [far.__ior__(np.roll(np.pad(s.cut,ring),(a,b),(0,1))[ring:-ring,ring:-ring]) for a in rr1 for b in rr1]; bad=far if form=="H" else np.zeros_like(s.cut)
            for a,b in zip(*np.nonzero(bad)): nd[2*a:2*a+3,2*b:2*b+3]=False
            t=np.zeros_like(nd)
            for a,b in zip(*np.nonzero(~s.sol)): t[2*a:2*a+3,2*b:2*b+3]=True
            nd&=t
        s.ni=-np.ones(nd.shape,int); s.ni[nd]=np.arange(nd.sum()); s.nn=int(nd.sum()); s.N=s.nz+2*s.nn+1; s.L=[s.N,s.N+1]; s.key=s.cut.tobytes()
    def rows(s,X):
        """columns (global index) and u, v, ux, uy, vx, vy at points of one form"""
        h=s.h; n=len(X); ds=lin(X,1,0,-s.c[0]); dt=lin(X,0,1,-s.c[1]); d=(ds*ds+dt*dt+(-R0*R0))*(1/(2*R0)); wal=[lin(X,1,0,0),lin(X,-1,0,LX),lin(X,0,1,0),lin(X,0,-1,LY)]
        Pw=sum([w.pw(-1) for w in wal[1:]],wal[0].pw(-1)); Pb=d.pw(-1); W=(Pw+Pb).pw(-1); K=Pw*Pb*W; sh=Pb*W; H=sh*sh*3+sh*sh*sh*(-2)
        idx=[]; col=[]; vel=lambda f:(f.a[2],-f.a[1],f.a[4],f.a[5],-f.a[3],-f.a[4])
        for k,f in ((s.L[0],H*dt),(s.L[1],H*ds*(-1)),(s.N-1,H)): idx.append(np.full(n,k)); col.append(vel(f))
        ci=np.clip((X[:,0]/h).astype(int),0,s.nx-1); cj=np.clip((X[:,1]/h).astype(int),0,s.ny-1)
        if s.nz:
            G=[W*W]; [G.append(G[-1]*K) for _ in range(3)]
            for a in (-1,0,1):
                for b in (-1,0,1):
                    p,q=ci+a,cj+b; ok=(p>=0)&(p<s.nx)&(q>=0)&(q<s.ny); z=np.where(ok,s.zi[np.clip(p,0,s.nx-1),np.clip(q,0,s.ny-1)],-1)
                    if (z<0).all(): continue
                    tx,ty=X[:,0]/h-p-.5,X[:,1]/h-q-.5; f,f1,f2=beta(tx); g,g1,g2=beta(ty); B=J(f*g,f1*g/h,f*g1/h,f2*g/h/h,f1*g1/h/h,f*g2/h/h); xi,et=J(tx,0*tx+1/h,0*tx,0*tx,0*tx,0*tx),J(ty,0*tx,0*tx+1/h,0*tx,0*tx,0*tx)
                    GB=[g_*B for g_ in G]; px=[None,xi,xi*xi]; py=[None,et,et*et]
                    for t,(k,u,v) in enumerate(TM):
                        F=GB[k]; F=F*px[u] if u else F; F=F*py[v] if v else F; idx.append(np.where(z<0,-1,z*len(TM)+t)); col.append(vel(F))
        if s.nn:
            f,f1=q2(X[:,0]/h-ci); g,g1=q2(X[:,1]/h-cj); w,wx,wy=(1.,0.,0.) if s.form not in "NP" else (lambda e:(e.a[0],e.a[1],e.a[2]))(d*(d+.5).pw(-1)); O=np.zeros(n)
            for a in range(3):
                for b in range(3):
                    z=s.ni[2*ci+a,2*cj+b]
                    if (z<0).all(): continue
                    v=f[:,a]*g[:,b]; F,Fx,Fy=v*w,f1[:,a]*g[:,b]/h*w+v*wx,f[:,a]*g1[:,b]/h*w+v*wy
                    for q in (0,1): idx.append(np.where(z<0,-1,s.nz+2*z+q)); col.append((F,O,Fx,Fy,O,O) if q==0 else (O,F,O,O,Fx,Fy))
        return np.array(idx).T,np.array(col).transpose(2,1,0),ci*s.ny+cj
    def build(s,rho=0.,old=None):
        N=s.N+2; A=np.zeros((N,N)); M=np.zeros((N,N)); r=np.zeros(N); I,C,cell=s.rows(s.X); w=s.W; s.Rs=[]; s.rho=rho; wo=old(s.X) if old else None; B=[]
        od=np.argsort(cell,kind="stable")
        for g in np.split(od,np.nonzero(np.diff(cell[od]))[0]+1):
            i=I[g].max(0); k=np.nonzero(i>=0)[0]; i=i[k]; c=C[g][:,:,k]; q=np.sqrt(w[g])[:,None]; E=np.concatenate([c[:,2]*q*2**.5,c[:,5]*q*2**.5,(c[:,3]+c[:,4])*q]); V=np.concatenate([c[:,0]*q,c[:,1]*q]); A[np.ix_(i,i)]+=E.T@E; M[np.ix_(i,i)]+=V.T@V; tq=lambda R: np.linalg.qr(R,mode='r') if len(R)>R.shape[1] else R; s.Rs.append((i,tq(E),tq(V)))
            if old: r[i]+=c[:,0].T@(w[g]*wo[g,0])+c[:,1].T@(w[g]*wo[g,1])
            a,b=divmod(cell[g[0]],s.ny)
            if s.form!="Z" and (not s.cut[a,b] or s.form=="P"):
                y=(s.X[g]-[(a+.5)*s.h,(b+.5)*s.h])/s.h; dv=c[:,2]+c[:,5]; z=np.zeros((3,N)); z[:,i]=np.stack([w[g]@dv,(w[g]*y[:,0])@dv,(w[g]*y[:,1])@dv])/s.h; B.append(z)
        s.A,s.M,s.r=A,M*rho,r*rho; s.B=np.concatenate(B) if B else np.zeros((0,N)); return s
    def solve(s,U,dt=None):
        """returns coefficients and force on the fluid"""
        K=s.A+(s.M/dt if dt else 0); b=s.r/dt if dt else 0*s.r; N=s.N; f=np.arange(N); d=np.sqrt(np.diag(K)[:N]); T=np.zeros((N,N)); m=0
        gr=[np.arange(i,i+len(TM)) for i in range(0,s.nz,len(TM))]+[np.array([i]) for i in range(s.nz,N)]
        for g in gr:
            g=g[d[g]>1e-140]
            if not len(g): continue
            e,V=np.linalg.eigh(K[np.ix_(g,g)]/d[g][:,None]/d[g][None]); q=e>1e-12*e[-1]; T[np.ix_(g,np.arange(m,m+q.sum()))]=V[:,q]/np.sqrt(e[q])/d[g][:,None]; m+=int(q.sum())
        T=T[:,:m]; v=np.zeros(N+2); v[s.L]=U; Bf=s.B[:,:N]@T; TT=np.zeros((N+2,m)); TT[:N]=T; al=(s.rho/dt)**.5 if dt else 0.; Kt=np.zeros((m,m)); RR=[]
        for i,E,V in s.Rs:
            R=np.concatenate([E,V*al]) if dt else E; t=TT[i]; j=np.nonzero(t.any(0))[0]; q=R@t[:,j]; Kt[np.ix_(j,j)]+=q.T@q; RR.append((i,R,j,q))
        def rowres(x,U_):
            o=np.zeros(m); F=np.zeros(2)
            for i,R,j,q in RR:
                l=(i==s.L[0])*U_[0]+(i==s.L[1])*U_[1]; r=q@x[j]+R@l; o[j]+=q.T@r; 
                for n_ in (0,1):
                    z=np.nonzero(i==s.L[n_])[0]
                    if len(z): F[n_]+=R[:,z[0]]@r
            return o,F
        U=np.asarray(U,float); tb=T.T@b[:N]; x0=0.
        if len(Bf):
            u_,sv,Vt=np.linalg.svd(Bf); rk=int((sv>1e-9*sv[0]).sum()); s.rank=(len(Bf),rk); Z=Vt[rk:].T; g=-(s.B@v); x0=Vt[:rk].T@((u_[:,:rk].T@g)/sv[:rk]); 
        else: Z=np.eye(m); s.rank=(0,0); x0=np.zeros(m)
        Kz=Z.T@Kt@Z; y=np.zeros(len(Kz)); tr=np.trace(Kz)/len(Kz)
        for rd in 10.**np.arange(-15,-6):
            try: c=sl.cho_factor(Kz+rd*tr*np.eye(len(Kz))); break
            except np.linalg.LinAlgError: pass
        s.rd=rd
        for _ in range(6): y=y+sl.cho_solve(c,Z.T@(tb-rowres(x0+Z@y,U)[0]))
        x=x0+Z@y; v[:N]=T@x; o,F=rowres(x,U); F=F-b[s.L]
        if len(Bf): p=np.linalg.lstsq(Bf.T,-(o-tb),rcond=1e-9)[0]; F=F+(s.B.T@p)[s.L]
        s.v=v; return v,F
    def at(s,X,U):
        o=np.tile(np.asarray(U,float),(len(X),1)); k=np.hypot(X[:,0]-s.c[0],X[:,1]-s.c[1])>R0
        if k.any(): I,C,_=s.rows(X[k]); o[k]=np.einsum("ikj,ij->ik",C[:,:2],np.where(I>=0,s.v[I],0))
        return o
def path(form,m,c0,U,dt,steps,rho,pre=None):
    """same rule as the shared interface: steady start, then backward Euler, old velocity at the same point"""
    S=Sp(form,m,c0).build(); _,F0=S.solve(U); out=[]
    for k in range(1,steps+1):
        T=Sp(form,m,(c0[0]+U[0]*k*dt,c0[1]+U[1]*k*dt)).build(rho,lambda X,S=S: S.at(X,U)); v,F=T.solve(U,dt); w=T.at(T.X,U)-S.at(T.X,U); out.append((F,float(np.sqrt(T.W@(w**2).sum(1))),T.key!=S.key)); S=T
    return F0,out
if __name__=="__main__":
    a=sys.argv
    if a[1]=="rest":
        for g in [float(x) for x in a[3].split(",")]:
            for m in [int(x) for x in a[4].split(",")]:
                for form in a[2].split(","):
                    for x in [float(z) for z in a[5].split(",")]:
                        t=time.time(); S=Sp(form,m,(x,R0+g)).build(); v,Fy=S.solve((0,-1.)); Fx=S.solve((1.,0))[1]; print("REST",form,"1/h",m,"gap",g,"x",x,"approach %.6e along %.6e"%(-Fy[1],Fx[0]),"unknowns",S.N,"rows, rank",S.rank,"ridge %.0e"%S.rd,"half entries",int(np.count_nonzero(S.A)//2+np.count_nonzero(S.B)),"%.0fs"%(time.time()-t),flush=True)
