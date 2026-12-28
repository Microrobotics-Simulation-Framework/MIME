"""second form, every face owns a stream function (R6MT2). Interface: IFACE.md of the materials test. Dense direct solve.
flow = curl( open share x lattice field + sum over sights: share x (field of that face) ) + swelling bodies' even source; inside a body each face may bend, a body that can be squeezed has a free inner flow"""
import math, os, numpy as np, scipy.linalg as sl, triangle
from geom import *
OPT=dict(D=2.,nq=int(os.environ.get('MT2_NQ',7)),fine=float(os.environ.get('MT2_FINE',1.)),cut=1e-11,deg=3,nb=int(os.environ.get('MT2_NB',1)),gp=int(os.environ.get('MT2_GP',0)),ea=int(os.environ.get('MT2_EA',1)),eb=int(os.environ.get('MT2_EB',0)),bend=int(os.environ.get('MT2_BEND',1)))
g_=lambda n: (lambda x,w: ((x+1)/2,w/2))(*np.polynomial.legendre.leggauss(n))
def star(P):
    """a point that sees the whole outline"""
    a,b=P,np.roll(P,-1,0); n=np.stack([-(b-a)[:,1],(b-a)[:,0]],1); n/=np.hypot(*n.T)[:,None]; lo,hi=P.min(0),P.max(0); X=np.concatenate([np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],81) for i in (0,1)]),2).reshape(-1,2),[P.mean(0)]]); m=((X[:,None]-a[None])*n[None]).sum(2).min(1); i=m.argmax()
    if m[i]<=0: raise NotImplementedError('swelling body no point of which sees all of its outline')
    return X[i]
U0=np.array([math.cos(.7321),math.sin(.7321)])
class Source:
    """even source over a polygon, strength 1: speed, its slopes, stream function outside (counted from the ray c + t U0)"""
    def __init__(s,P): s.P=P; q=np.roll(P,-1,0); s.A=.5*cr(P,q).sum(); s.c=star(P); s.z0=P[:,0]+1j*P[:,1]; s.z1=np.roll(s.z0,-1); s.d=s.z1-s.z0; s.a=np.conj(s.d)/s.d; s.b=np.conj(s.z0)-s.a*s.z0
    def vel(s,X,ins):
        z=(X[:,0]+1j*X[:,1])[:,None]; lam=np.log((z-s.z0+1e-300)/(z-s.z1+1e-300)); k=s.a*z+s.b; W=((-s.a*s.d+k*lam).sum(1))/2j/(2*math.pi*s.A); W1=((s.a*lam+k*(1/(z-s.z0+1e-300)-1/(z-s.z1+1e-300))).sum(1))/2j/(2*math.pi*s.A); i=ins/(2*s.A)
        zc=X[:,0]+1j*X[:,1]; return np.stack([W.real+i*X[:,0],-W.imag+i*X[:,1]]),np.stack([W1.real+i,-W1.imag,-W1.imag,-W1.real+i])      # ux, uy ; ux_x, ux_y, uy_x, uy_y
    def psi(s,X):
        z=X[:,0]+1j*X[:,1]; zc=s.c[0]+1j*s.c[1]; u=U0[0]+1j*U0[1]; v=(z-zc)/u; L0=np.log(abs(v))+1j*(np.angle(v)%(2*math.pi)); Z=z[:,None]; P=lambda y: s.a*y*y/2+s.b*y; R=(z-zc)[:,None]; pz=P(Z); l1=np.log((Z-s.z1+1e-300)/R); l0=np.log((Z-s.z0+1e-300)/R)
        G=((P(s.z1)-pz)*l1-(P(s.z0)-pz)*l0-s.a*(s.z1**2-s.z0**2)/4-(s.a*Z/2+s.b)*s.d).sum(1)/2j; F=L0/(2*math.pi)+G/(2*math.pi*s.A); v,g=s.vel(X,np.zeros(len(X))); return np.stack([F.imag,-v[1],v[0],-g[2],-g[3],g[1]])
    def cross(s,A,B):
        """turns of the ray passed going from A to B, anticlockwise +"""
        a,b=A-s.c,B-s.c; ya,yb=cr(U0,a),cr(U0,b); f=(ya<0)!=(yb<0); den=np.where(f,ya-yb,1.); x=a@U0+(ya/den)*((b-a)@U0); return np.where(f&(x>0),np.where(ya<0,1,-1),0)
def bspl(t):
    a=abs(t); g=np.sign(t); u=np.maximum(2-a,0); v=np.maximum(1-a,0); return u**3/6-4*v**3/6,g*(-u**2/2+2*v**2),u-4*v
def smooth(t):
    """0 to 1, jets of a jet"""
    x=np.clip(t[0],0,1); return comp(3*x*x-2*x**3,6*x-6*x*x,np.where((t[0]>0)&(t[0]<1),6-12*x,0),t)
class Form:
    def __init__(s,sc,h,off):
        s.sc=sc; s.h=h; s.off=np.array(off,float); s.G=G=Geo(sc,OPT['D']*h); M=s.M=[None]+[b['mat'] for b in sc['bodies']]; s.rigid=[m is not None and m['mu'] is None for m in M]; nb=s.nb=G.nb; s.nc=(OPT['deg']+1)*(OPT['deg']+2)//2
        col=0; s.lab=[]
        def new(n,*l): nonlocal col; col+=n; s.lab.append((col-n,col,l)); return col-n
        s.Q={k:(new(1,'Q',k),Source(G.B[k-1])) for k in range(1,nb+1) if not s.rigid[k] and (M[k]['rate'] or M[k]['lam'] is not None)}
        # owner of a piece
        s.own=[]
        for q in G.pieces: s.own.append(('wall',) if q.reg[0]==-1 else next((('rigid',r) for r in q.reg if s.rigid[r]),('soft',)))
        for v,l in G.cpieces.items():
            o={s.own[i] for i in l if s.own[i][0]!='soft'}
            if len(o)>1: raise NotImplementedError('rigid body touches a wall or another rigid body')
        # wall chains: pieces joined through nodes; constant of the first is 0
        W=[i for i,o in enumerate(s.own) if o[0]=='wall']; s.chain={}; n=0; tr={}; adj={}
        for i in W:
            for a,b in zip(G.pieces[i].ch[:-1],G.pieces[i].ch[1:]): adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        s.nodeturn={}                                              # node -> (chain, turns of each source from the chain's start)
        for i in W:
            v=G.pieces[i].ch[0]
            if v in s.nodeturn: continue
            s.flood(v,('w',n),adj); n+=1
        s.wc={('w',0):None}
        for k in range(1,n): s.wc[('w',k)]=new(1,'c',k)
        s.rg={}
        for k in range(1,nb+1):
            if s.rigid[k]:
                s.rg[k]=new(4,'r',k); adj={}
                for i,o in enumerate(s.own):
                    if o==('rigid',k):
                        c=G.pieces[i].ch
                        for a,b in zip(c[:-1],c[1:]): adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
                for v in list(adj):
                    if (v,k) not in s.nodeturn: s.flood(v,k,adj,k)
        s.cen={k:s.centre(G.B[k-1]) for k in range(1,nb+1)}
        s.corn={}
        for v,l in G.cpieces.items():
            o=[s.own[i] for i in l if s.own[i][0]!='soft']
            if len(o)<len(l):
                if o and s.Q: raise NotImplementedError('a body that changes volume beside a soft body that touches a wall or a rigid one')
                s.corn[v]=(o[0],s.nodeturn[v][0] if o[0][0]=='wall' else None) if o else new(s.nc,'k',v)
        s.fade={}
        for i,q in enumerate(G.pieces):
            if not q.closed: s.fade[i]=[min([q.L/2,h]+(OPT['nb'] or 0)*[G.pieces[j].L for j in G.cpieces[v] if j!=i and s.own[j][0]!='wall']) for v in (q.ch[0],q.ch[-1])]
        s.ng=col; s.lat={}; s.ncol=col
    def centre(s,P): q=np.roll(P,-1,0); c=cr(P,q); return ((P+q)*c[:,None]).sum(0)/(3*c.sum())
    def flood(s,v,name,adj,k=None):
        key=lambda a: a if k is None else (a,k); s.nodeturn[key(v)]=(name,{b:0 for b in s.Q}); st=[v]
        while st:
            a=st.pop()
            for b in adj[a]:
                if key(b) not in s.nodeturn: s.nodeturn[key(b)]=(name,{q:s.nodeturn[key(a)][1][q]+int(S.cross(s.G.V[[a]],s.G.V[[b]])[0]) for q,(_,S) in s.Q.items()}); st.append(b)
    def index(s,kind,I,J):
        o=np.empty(16,int)
        for m in range(16):
            key=(kind,I+m//4,J+m%4)
            if key not in s.lat: s.lat[key]=s.ncol; s.ncol+=1
            o[m]=s.lat[key]
        return o
    def own_(s,key,n):
        if key not in s.lat: s.lat[key]=s.ncol; s.ncol+=n
        return np.arange(s.lat[key],s.lat[key]+n)
    def poly(s,x,v,lo,hi):
        """jets of the monomials of degree lo to hi about a node"""
        n=len(x); y=[lin(x,s.G.V[v],np.array(d))/s.h for d in ([1.,0],[0,1.])]; pw=[[con(1.,n)],[con(1.,n)]]
        for d in range(hi): pw[0].append(mul(pw[0][-1],y[0])); pw[1].append(mul(pw[1][-1],y[1]))
        return np.stack([mul(pw[0][i],pw[1][j]) for i in range(hi+1) for j in range(hi+1-i) if i+j>=lo],2)
    def along(s,i,X):
        """jets of the length along a piece"""
        q=s.G.pieces[i]
        if q.arc is None: return lin(X,q.P[0],q.t[0])
        c,R,g=q.arc; y=X-c; u=q.P[0]-c; m=q.P[len(q.P)//2]-c; r2=np.maximum((y**2).sum(1),1e-300); sg=g; half=ang(u,m)*sg%(2*math.pi); a=sg*np.arctan2(cr(np.repeat(m[None],len(y),0),y),y@m)+half; x,y_=y.T; o=np.stack([a,-y_/r2*sg,x/r2*sg,2*x*y_/r2**2*sg,(y_*y_-x*x)/r2**2*sg,-2*x*y_/r2**2*sg]); return o*q.L/(2*half)
    def ends(s,e,x): l=s.along(e,x); f0,f1=s.fade[e]; z=-l; z[0]+=s.G.pieces[e].L; return smooth(l/f0),smooth(z/f1)
    def owned(s,o,X,psis,turn):
        """columns and jets (6, n, m) of a wall's or rigid body's stream function; turn: turns counted along the path to it"""
        n=len(X); ix=[]; J=[]
        if o[0][0]=='wall':
            c=s.wc[o[1]]
            if c is not None: ix.append(c); J.append(con(1.,n))
        else:
            k=o[0][1]; b=s.rg[k]; y=lin(X,s.cen[k],np.array([0.,1.])); x=lin(X,s.cen[k],np.array([1.,0.])); sp=-.5*(mul(x,x)+mul(y,y)); ix+=[b,b+1,b+2,b+3]; J+=[y,-x,sp,con(1.,n)]
        for q,(c,S) in s.Q.items(): z=-psis[q].copy(); z[0]-=turn[q]; ix.append(c); J.append(z)
        return ix,(np.stack(J,2) if J else np.zeros((6,n,0)))
    def cells(s,X,r):
        """groups of points of region r in one lattice cell: (points, columns, v (2, n, m), grad (4, n, m) = ux_x, ux_y, uy_x, uy_y)"""
        G=s.G; h=s.h; n=len(X); O,H0,fr=G.reg[r].shares(X,OPT['gp']); kap=G.reg[r].kap; soft=r>0 or OPT['bend']; ps={}
        if r>0 and s.rigid[r]: raise ValueError
        for q,(c,S) in s.Q.items():
            if any(s.own[o['e']][0]!='soft' for o in O): ps[q]=S.psi(X)
        turns=[]
        for o in O:
            ow=s.own[o['e']]; t={}
            if ow[0]!='soft' and s.Q:
                q=G.pieces[o['e']]
                for b,(c,S) in s.Q.items():
                    if o['tail'] is None:
                        p=o['p']; a=G.V[q.ch[0]][None]; ref=s.nodeturn[q.ch[0] if ow[0]=='wall' else (q.ch[0],ow[1])][1][b]
                        if q.closed or len(q.ch)>2: a=G.V[np.array(q.ch)[np.array([np.hypot(*(q.P-z).T).argmin() for z in p])]]; ref=np.array([s.nodeturn[q.ch[j] if ow[0]=='wall' else (q.ch[j],ow[1])][1][b] for j in [np.hypot(*(q.P-z).T).argmin() for z in p]])
                        t[b]=ref+S.cross(np.broadcast_to(a,p.shape),p)+S.cross(p,X[o['i']])
                    else:
                        T=o['tail']; P=np.array(T.path); j=np.hypot(*(q.P-P[-1]).T).argmin(); ref=s.nodeturn[q.ch[j] if ow[0]=='wall' else (q.ch[j],ow[1])][1][b]; t[b]=ref+S.cross(q.P[[j]],P[[-1]])[0]+sum(S.cross(P[[m+1]],P[[m]])[0] for m in range(len(P)-1))+S.cross(P[:1]+0*X[o['i']],X[o['i']])
            turns.append(t)
        U={q:S.vel(X,np.full(n,float(r==q))) for q,(c,S) in s.Q.items()}
        C=np.floor((X-s.off)/h).astype(int); _,g=np.unique(C[:,0]*100003+C[:,1],return_inverse=True); g=g.ravel(); od=np.argsort(g,kind='stable'); br=np.r_[0,np.flatnonzero(np.diff(g[od]))+1,n]; pos=np.empty(n,int)
        inv_=[]
        for o in O: m=np.full(n,-1); m[o['i']]=np.arange(len(o['i'])); inv_.append(m)
        bends={}
        if soft:
            for o in O:
                if o['e'] not in bends: sd=G.reg[r].near(o['e'],X)[3]; bends[o['e']]=mul(sd,sd)/h**2
        for a,b in zip(br[:-1],br[1:]):
            p=od[a:b]; x=X[p]; I,J=C[p[0]]; t=(x-s.off)/h-[I,J]; k=np.arange(-1,3); fx=bspl(t[:,:1]-k); fy=bspl(t[:,1:]-k); two=lambda a,b: (a[:,:,None]*b[:,None,:]).reshape(len(p),16); B=np.stack([two(fx[0],fy[0]),two(fx[1],fy[0])/h,two(fx[0],fy[1])/h,two(fx[2],fy[0])/h**2,two(fx[1],fy[1])/h**2,two(fx[0],fy[2])/h**2]); w=lambda H: mul(H[:,:,None]*np.ones((1,1,B.shape[2])),B)
            ix=[s.index('P',I,J)]; cols=[w(H0[:,p])]; Kp=H0[:,p]
            for g_ in range(OPT['gp']): Kp=mul(Kp,kap[:,p]*h); ix.append(s.index(('g',g_),I,J)); cols.append(w(Kp))
            byS={}
            for o,m,t_ in zip(O,inv_,turns):
                j=m[p]; ok=j>=0
                if not ok.any(): continue
                H=np.zeros((6,len(p))); H[:,ok]=o['H'][:,j[ok]]
                if not H.any(): continue
                e=o['e']; ow=s.own[e]
                if ow[0]=='soft': byS[e]=byS.get(e,0)+H
                else:
                    tn={q:np.where(ok,np.broadcast_to(v,m.max()+1)[j],0) for q,v in t_.items()}; nm=(ow,s.nodeturn[G.pieces[e].ch[0]][0]) if ow[0]=='wall' else (ow,None); i_,Jt=s.owned(nm,x,{q:v[:,p] for q,v in ps.items()},tn); ix.append(np.array(i_,int)); cols.append(mul(H[:,:,None]*np.ones((1,1,Jt.shape[2])),Jt))
                if soft:
                    D2=mul(H,bends[e][:,p]); q=G.pieces[e]
                    if q.closed or not OPT['eb']: ix.append(s.index(('b',e,r),I,J)); cols.append(w(D2))
                    else:
                        F0,F1=s.ends(e,x); ix.append(s.index(('b',e,r),I,J)); cols.append(w(mul(D2,mul(F0,F1))))
                        for v,F,k in ((q.ch[0],F0,0),(q.ch[-1],F1,1)):
                            K=mul(D2,con(1.,len(p))-F)
                            if K.any(): Jt=s.poly(x,v,0,OPT['eb']-1); ix.append(s.own_(('be',e,k,r),Jt.shape[2])); cols.append(mul(K[:,:,None]*np.ones((1,1,Jt.shape[2])),Jt))
            for e,H in byS.items():
                q=G.pieces[e]
                if q.closed: ix.append(s.index(('f',e),I,J)); cols.append(w(H)); continue
                F0,F1=s.ends(e,x); ix.append(s.index(('f',e),I,J)); cols.append(w(mul(H,mul(F0,F1))))
                for v,F,k in ((q.ch[0],F0,0),(q.ch[-1],F1,1)):
                    K=mul(H,con(1.,len(p))-F)
                    if not K.any(): continue
                    if OPT['ea']: Jt=s.poly(x,v,2,3); ix.append(s.own_(('fe',e,k),Jt.shape[2])); cols.append(mul(K[:,:,None]*np.ones((1,1,Jt.shape[2])),Jt))
                    c=s.corn[v]
                    if isinstance(c,tuple): i_,Jt=s.owned(c,x,{},{})
                    else:
                        Jt=s.poly(x,v,0,OPT['deg']); i_=np.arange(c,c+s.nc)
                    ix.append(np.array(i_,int)); cols.append(mul(K[:,:,None]*np.ones((1,1,Jt.shape[2])),Jt))
            P=np.concatenate(cols,2); ix=np.concatenate(ix); v=np.stack([P[2],-P[1]]); g4=np.stack([P[4],P[5],-P[3],-P[4]])
            if s.Q: ix=np.r_[ix,[c for c,_ in s.Q.values()]]; v=np.concatenate([v,np.stack([U[q][0][:,p] for q in s.Q],2)],2); g4=np.concatenate([g4,np.stack([U[q][1][:,p] for q in s.Q],2)],2)
            if r>0 and s.M[r]['lam'] is not None:
                L=w(fr[:,p]); Z=0*L[0]; ix=np.r_[ix,s.index(('u',r),I,J),s.index(('v',r),I,J)]; v=np.concatenate([v,np.stack([L[0],Z]),np.stack([Z,L[0]])],2); g4=np.concatenate([g4,np.stack([L[1],L[2],Z,Z]),np.stack([Z,Z,L[1],L[2]])],2)
            u,iv=np.unique(ix,return_inverse=True)
            if len(u)<len(ix):
                E=np.zeros((len(ix),len(u))); E[np.arange(len(ix)),iv]=1; v=v@E; g4=g4@E; ix=u
            yield p,ix,v,g4
    def rig(s,X,k):
        y=X-s.cen[k]; v=np.zeros((2,len(X),3)); v[0,:,0]=1; v[1,:,1]=1; v[0,:,2]=-y[:,1]; v[1,:,2]=y[:,0]; return s.rg[k]+np.arange(3),v
    def points(s):
        """triangles that follow every outline, small beside corners and in films; Gauss points"""
        G=s.G; h=s.h; seg=np.array([e for e in G.side if e[0]<e[1]],int); pc=[]; q=.5/OPT['fine']
        for i,p in enumerate(G.pieces): pc.append((p.P[:-1],p.P[1:]))
        op=[e for e in seg if min(G.side[tuple(e)],G.side[tuple(e[::-1])])==-2]
        def dist(X):
            o=[]
            for a,b in pc:
                m=np.full(len(X),1e9)
                for u,v in zip(a,b): d=v-u; t=np.clip((X-u)@d/(d@d),0,1); m=np.minimum(m,np.hypot(*(X-u-t[:,None]*d).T))
                o.append(m)
            return np.sort(np.stack(o,1),1)
        cv=np.array(sorted(G.corner)) if G.corner else np.zeros(0,int); Lc=[min([G.pieces[j].L for j in G.cpieces.get(v,[])] or [1.]) for v in cv]
        if len(cv):
            dc=dist(G.V[cv]); fl=[]
            for v,L,d in zip(cv,Lc,dc): d=d[d>1e-9]; fl.append(min([L,h]+[d[0]] if len(d) else [L,h]))
            fl=.04*np.array(fl)/OPT['fine']
        def size(X):
            d=dist(X); z=np.full(len(X),.35*h/OPT['fine'])
            if d.shape[1]>1: k=.7*q*(d[:,0]+d[:,1]); k=np.maximum(k,fl[np.hypot(X[:,None,0]-G.V[cv,0],X[:,None,1]-G.V[cv,1]).argmin(1)]) if len(cv) else k; z=np.minimum(z,k)
            return z
        m=triangle.triangulate(dict(vertices=G.V,segments=seg),'pq25a%g'%(.45*(.35*h/OPT['fine'])**2))
        for _ in range(25):
            e=m['vertices'][m['triangles']]; A=abs(cr(e[:,1]-e[:,0],e[:,2]-e[:,0]))/2; w=.45*size(e.mean(1))**2
            if (A<=w).all(): break
            m['triangle_max_area']=np.maximum(w,A/6)[:,None]; m=triangle.triangulate(m,'rpq25a')
        x,w=g_(OPT['nq']); a,b=np.repeat(x,len(x)),np.tile(x,len(x)); L=np.stack([1-a,a*(1-b),a*b],1); wq=np.repeat(w,len(w))*np.tile(w,len(w))*a*2; e=m['vertices'][m['triangles']]; A=abs(cr(e[:,1]-e[:,0],e[:,2]-e[:,0]))/2; X=np.einsum('qa,tad->tqd',L,e).reshape(-1,2); s.ntri=len(e); return X,(A[:,None]*wq).ravel(),np.repeat(G.where(e.mean(1)),len(wq))
    def flow(s,Y):
        Y=np.asarray(Y,float); o=np.zeros((s.Z.shape[1],len(Y),2)); R=s.G.where(Y)
        out=~inpoly(Y,s.G.room)&(ms_seg(Y,s.G.room,s.sc['open'])>1e-6)         # behind a wall nothing moves
        for r in range(s.nb+1):
            j=np.flatnonzero((R==r)&~out)
            if not len(j): continue
            if s.rigid[r]: ix,v=s.rig(Y[j],r); o[:,j]=np.einsum('dni,im->mnd',v,s.Z[ix]); continue
            for c in range(0,len(j),40000):
                q=j[c:c+40000]; n0=s.ncol
                for p,ix,v,g in s.cells(Y[q],r): k=ix<len(s.Z); o[:,q[p]]=np.einsum('dni,im->mnd',v[:,:,k],s.Z[ix[k]])
        return o
def ms_seg(X,P,sides):
    m=np.full(len(X),1e9)
    for i in sides: a=P[i]; d=P[(i+1)%len(P)]-a; t=np.clip((X-a)@d/(d@d),0,1); m=np.minimum(m,np.hypot(*(X-a-t[:,None]*d).T))
    return m
class Answer: warn=False; mark=0.; F=None; W=0.; P=None
def solve(sc,h=1.,off=(.37,.21),old=None): return Form(sc,h,off).solve(old)
