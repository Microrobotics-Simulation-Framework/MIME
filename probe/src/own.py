# Periodic 2-D flow, units: cell and step. Pieces fly, are cut exactly by the lattice, and hand their load to a quadratic lattice field.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, numba as nb
a1,a2=.059715871789770,.470142064105115; b1,b2=.797426985353087,.101286507323456
QL=np.array([[1/3]*3,[a1,a2,a2],[a2,a1,a2],[a2,a2,a1],[b1,b2,b2],[b2,b1,b2],[b2,b2,b1]]); QW=np.array([.225]+[.132394152788506]*3+[.125939180544827]*3)
QL/=QL.sum(1)[:,None]; QW/=QW.sum()
@nb.njit(cache=False)
def clip(P,k,ax,c,sg,O):
    # keep sg*(P[ax]-c)>=0 ; rows: x,y,l0,l1,l2
    m=0
    for i in range(k):
        a=P[i]; b=P[(i+1)%k]; fa=sg*(a[ax]-c); fb=sg*(b[ax]-c)
        if fa>=0: O[m]=a; m+=1
        if (fa>0 and fb<0) or (fa<0 and fb>0):
            t=fa/(fa-fb); O[m]=a+t*(b-a); O[m,ax]=c; m+=1
    return m
@nb.njit(cache=False)
def cut(X,mass,QL,QW):
    cap=X.shape[0]*7*12; T=np.empty(cap,np.int64); C=np.empty((cap,2),np.int64); Z=np.empty((cap,2)); L=np.empty((cap,3)); W=np.empty(cap); q=0
    A=np.empty((16,5)); B=np.empty((16,5)); S=np.empty((16,5)); D=np.empty((16,5)); P=np.zeros((3,5))
    for t in range(X.shape[0]):
        for i in range(3):
            P[i,0]=X[t,i,0]; P[i,1]=X[t,i,1]; P[i,2:]=0; P[i,2+i]=1
        x0=int(np.floor(P[:,0].min())); x1=int(np.ceil(P[:,0].max()))
        for ix in range(x0,max(x1,x0+1)):
            k=clip(P,3,0,ix,1.,A)
            k=clip(A,k,0,ix+1,-1.,B)
            if k<3: continue
            y0=int(np.floor(B[:k,1].min())); y1=int(np.ceil(B[:k,1].max()))
            for iy in range(y0,max(y1,y0+1)):
                m=clip(B,k,1,iy,1.,S); m=clip(S,m,1,iy+1,-1.,D)
                for j in range(1,m-1):
                    a=D[0]; b=D[j]; c=D[j+1]
                    ar=(b[2]-a[2])*(c[3]-a[3])-(c[2]-a[2])*(b[3]-a[3])   # share of the piece (coordinates of the piece itself)
                    if ar==0: continue
                    if q+7>cap:
                        T=np.concatenate((T,T)); C=np.concatenate((C,C)); Z=np.concatenate((Z,Z)); L=np.concatenate((L,L)); W=np.concatenate((W,W)); cap*=2
                    for g in range(7):
                        for d in range(3): L[q,d]=QL[g,0]*a[2+d]+QL[g,1]*b[2+d]+QL[g,2]*c[2+d]
                        T[q]=t; C[q,0]=ix; C[q,1]=iy; W[q]=mass[t]*ar*QW[g]
                        Z[q,0]=QL[g,0]*a[0]+QL[g,1]*b[0]+QL[g,2]*c[0]-ix; Z[q,1]=QL[g,0]*a[1]+QL[g,1]*b[1]+QL[g,2]*c[1]-iy; q+=1
    return T[:q],C[:q],Z[:q],L[:q],W[:q]
def N1(x): return np.stack([(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)],-1)
def D1(x): return np.stack([4*x-3,4-8*x,4*x-1],-1)
class Rig:
    def __init__(s,n,b,rule='LEV',share=.1,m=2):
        s.n=n; s.b=b; s.rule=rule; s.s=share; s.N=2*n; s.nn=s.N**2
        T=[]
        for j in range(m*n):
            for i in range(m*n):
                p=np.array([[i,j],[i+1,j],[i+1,j+1],[i,j+1]])/m
                T+=[p[[0,1,2]],p[[0,2,3]]] if (i+j)%2==0 else [p[[0,1,3]],p[[1,2,3]]]
        s.X0=np.array(T); s.nt=len(T); s.m=np.full(s.nt,.5/m**2); s.pts0=s.points(s.X0)
        q=s.pts0; w=q['w']; P,Gx,Gy=q['P'],q['Gx'],q['Gy']; I=lambda a,b_: (a.T@sp.diags(w)@b_).tocsr()
        s.M=I(P,P); s.vol=np.asarray(P.T@w).ravel(); xx,yy,xy=I(Gx,Gx),I(Gy,Gy),I(Gy,Gx)   # xy[i,j]=int dy phi_i dx phi_j
        s.K=b*sp.bmat([[2*xx+yy,xy],[xy.T,2*yy+xx]]).tocsr(); s.MM=sp.block_diag([s.M,s.M]).tocsr()
        cell=(q['c'][:,0]%n)+n*(q['c'][:,1]%n); k=np.arange(len(w)); z=q['z']-.5
        Q=sp.csr_matrix((np.concatenate([np.ones(len(w)),z[:,0],z[:,1]]),(np.tile(k,3),np.concatenate([cell,cell+n*n,cell+2*n*n]))),(len(w),3*n*n))
        s.R=sp.hstack([Q.T@sp.diags(w)@Gx,Q.T@sp.diags(w)@Gy]).tocsr()[1:]
        s.reset=s.saddle(s.MM+share*s.K); s.proj=s.saddle(s.MM)
    def saddle(s,A): 
        return sl.splu(sp.bmat([[A,s.R.T],[s.R,None]]).tocsc())
    def sol(s,F,r):
        r=np.concatenate([r,np.zeros(s.R.shape[0])]); return F.solve(r)[:2*s.nn]
    def points(s,X):
        T,C,Z,L,W=cut(X,s.m,QL,QW); N=s.N; ax,ay=N1(Z[:,0]),N1(Z[:,1]); dx,dy=D1(Z[:,0]),D1(Z[:,1]); K=len(W)
        ii=np.stack([(2*C[:,0]+i)%N+N*((2*C[:,1]+j)%N) for j in range(3) for i in range(3)],-1).ravel(); ip=np.arange(0,9*K+1,9)
        mk=lambda a,b_: sp.csr_matrix(((b_[:,:,None]*a[:,None,:]).ravel(),ii,ip),(K,s.nn))
        E=sp.csr_matrix((L.ravel(),(np.repeat(np.arange(K),3),(3*T[:,None]+np.arange(3)).ravel())),(K,3*s.nt))
        return dict(t=T,c=C,z=Z,l=L,w=W,P=mk(ax,ay),Gx=mk(dx,ay),Gy=mk(ax,dy),E=E)
    def lin(s,B):  # nearest linear field on each piece from moments against its three corner functions
        B=np.asarray(B); Y=B.reshape(s.nt,3,-1); Y=(12/s.m)[:,None,None]*(Y-Y.sum(1,keepdims=True)/4); return Y.reshape(B.shape)
    def step(s,u,info=None):
        nn=s.nn; U=u.reshape(2,nn).T; q=s.pts0; W=lambda q: sp.diags(q['w'])
        old=s.rule=='OLD'; sk=(1-s.s) if old else 1.
        p0=s.lin(q['E'].T@(q['w'][:,None]*(q['P']@U)))
        Xh=s.X0+.5*p0.reshape(s.nt,3,2)
        q=s.points(Xh); B=(q['E'].T@W(q)@q['P']).tocsr()
        Mi=sp.kron(sp.diags(12/s.m),np.eye(3)-.25).tocsr(); C=Mi@B; Mh=B.T@C
        A=2*sp.block_diag([Mh,Mh])+sk*s.K
        v=s.sol(s.saddle(A),2*(B.T@p0).T.ravel()); V=v.reshape(2,nn).T
        p1=2*(C@V)-p0; X1=Xh+.5*p1.reshape(s.nt,3,2)
        r=s.points(X1); w=r['w']; pq=r['E']@p1; f=r['P'].T@(w[:,None]*pq)
        mis=s.vol-r['P'].T@w; dmax=0
        if s.rule!='OLD' and s.rule!='LATE':
            H=sp.csr_matrix((np.ones(len(w)),(r['t'],np.arange(len(w)))),(s.nt,len(w)))@W(r); gx,gy=(H@r['Gx']).tocsr(),(H@r['Gy']).tocsr()
            G=sp.vstack([gx,gy]).tocsr(); mi=np.tile(1/s.m,2); c=sp.csr_matrix(np.repeat(np.eye(2),s.nt,axis=0)); g=(G.T@c)
            S=sp.bmat([[G.T@sp.diags(mi)@G,-g],[-g.T,sp.eye(2)*s.m.sum()]]).tocsc()[1:,1:]
            th=np.concatenate([[0],sl.splu(S).solve(np.concatenate([mis[1:],[0,0]]))])
            d=(mi*(G@th[:nn])-c@th[nn:]).reshape(2,s.nt).T; dmax=np.abs(d).max(); dq=d[r['t']]
            f=f+r['Gx'].T@((w*dq[:,0])[:,None]*pq)+r['Gy'].T@((w*dq[:,1])[:,None]*pq)
        if not old and s.s*s.b>0:
            gx,gy=q['Gx']@V,q['Gy']@V; st=np.stack([2*gx[:,0],gx[:,1]+gy[:,0],2*gy[:,1]],-1)*s.b
            sig=r['E']@s.lin(q['E'].T@(q['w'][:,None]*st))*w[:,None]
            f=f+s.s*np.stack([r['Gx'].T@sig[:,0]+r['Gy'].T@sig[:,1],r['Gx'].T@sig[:,1]+r['Gy'].T@sig[:,2]],-1)
        u1=s.sol(s.reset,f.T.ravel())
        if info is not None: info.update(mis=np.abs(mis).max(),d=dmax)
        return u1
    def E(s,u): return .5*u@(s.MM@u)
    def P(s,u): return s.vol@u.reshape(2,s.nn).T
    def nodes(s): 
        g=np.arange(s.N)/2; x,y=np.meshgrid(g,g); return x.ravel(),y.ravel()
    def field(s,f):  # divergence-free (rows) projection of a point field
        x,y=s.nodes(); a,b=f(x,y); return s.sol(s.proj,s.MM@np.concatenate([a+0*x,b+0*x]))
