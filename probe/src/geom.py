"""outlines of a scene: nodes, pieces, regions, and what a point of a region sees (straight or round corners, along taut paths). Triples: value, x, y, xx, xy, yy (jets)."""
import math, numpy as np
import os
TOL=1e-9; TURN=float(os.environ.get("ARC_TURN",0))      # sides that turn by less (sine) are one curved face
def mul(a,b): return np.stack([a[0]*b[0],a[1]*b[0]+a[0]*b[1],a[2]*b[0]+a[0]*b[2],a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3],a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4],a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def comp(f,f1,f2,a): return np.stack([f,f1*a[1],f1*a[2],f2*a[1]**2+f1*a[3],f2*a[1]*a[2]+f1*a[4],f2*a[2]**2+f1*a[5]])
def inv(a): u=1/a[0]; return comp(u,-u*u,2*u**3,a)
def con(c,n): o=np.zeros((6,n)); o[0]=c; return o
def lin(X,p,g): o=np.zeros((6,len(X))); o[0]=(X-p)@g; o[1]=g[0]; o[2]=g[1]; return o
def rad(y):
    """distance to a point"""
    r=np.hypot(*y.T); u,v=y.T/np.maximum(r,1e-300); q=1/np.maximum(r,1e-300); return np.stack([r,u,v,v*v*q,-u*v*q,u*u*q])
def cr(a,b): return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def inpoly(X,P):
    c=np.zeros(len(X),bool)
    for a,b in zip(P,np.roll(P,-1,0)): m=(a[1]>X[:,1])!=(b[1]>X[:,1]); c^=m&(X[:,0]<(b[0]-a[0])*(X[:,1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
class Piece: pass
class Geo:
    def __init__(s,sc,D):
        s.D=D; room=np.array(sc['room'],float); B=[np.array(b['poly'],float) for b in sc['bodies']]; s.B=B; s.room=room; polys=[room]+B; allp=np.concatenate(polys); V=[]
        idx=[]
        for p in allp:
            for i,v in enumerate(V[-300:]): pass
            idx.append(None)
        key=np.arange(len(allp))
        for i in range(len(allp)):
            d=np.hypot(*(allp[:i]-allp[i]).T) if i else np.zeros(0); j=np.flatnonzero(d<TOL)
            if len(j): key[i]=key[j[0]]
        u,ix=np.unique(key,return_inverse=True); s.V=V=allp[u]; side={}; at=0; s.opn=set()
        def split(a,b):
            d=V[b]-V[a]; L=np.hypot(*d); y=V-V[a]; t=y@d/L; o=np.flatnonzero((abs(cr(y,d))/L<TOL)&(t>TOL)&(t<L-TOL)); c=[a,*o[np.argsort(t[o])],b]; return list(zip(c[:-1],c[1:]))
        for k,P in enumerate(polys):
            m=ix[at:at+len(P)]; at+=len(P)
            for i in range(len(P)):
                for a,b in split(m[i],m[(i+1)%len(P)]):
                    a,b=int(a),int(b)
                    if k==0: side.setdefault((a,b),0); side[(b,a)]=-2 if i in sc['open'] else -1
                    else: side[(a,b)]=k; side.setdefault((b,a),0)
        s.side=side; s.nb=len(B)
        # undirected edges, each once; kind = pair of regions
        und=[(a,b) for a,b in side if a<b]; inc={}
        for a,b in und: inc.setdefault(a,[]).append((a,b)); inc.setdefault(b,[]).append((a,b))
        pair=lambda e: tuple(sorted((side[e],side[e[::-1]]))); up={e:e for e in und}
        def root(e):
            while up[e]!=e: e=up[e]
            return e
        s.corner=set()
        for v,l in inc.items():
            if len(l)==2 and pair(l[0])==pair(l[1]) and pair(l[0])[0]>-1:
                t=[V[sum(e)-v]-V[v] for e in l]; t=[q/np.hypot(*q) for q in t]
                if t[0]@t[1]<0 and abs(cr(t[0],t[1]))<TURN: up[root(l[0])]=root(l[1]); continue
            s.corner.add(v)
        grp={}
        for e in und: grp.setdefault(root(e),[]).append(e)
        s.pieces=[]
        for es in grp.values():
            a=pair(es[0]);
            if a[0]==-2: continue
            q=Piece(); q.reg=a; deg={}
            for e in es: deg.setdefault(e[0],[]).append(e); deg.setdefault(e[1],[]).append(e)
            ends=[v for v in deg if v in s.corner or len(deg[v])==1]; v=ends[0] if ends else es[0][0]; ch=[v]; left=set(es)
            while left:
                e=[e for e in deg[ch[-1]] if e in left][0]; left.discard(e); ch.append(sum(e)-ch[-1])
            if side[(ch[0],ch[1])]!=max(a): ch=ch[::-1]                     # region max(a) on the left
            q.ch=ch; q.closed=ch[0]==ch[-1]; q.P=V[ch]; q.t=np.diff(q.P,axis=0); q.l=np.hypot(*q.t.T); q.t=q.t/q.l[:,None]; q.n=np.stack([-q.t[:,1],q.t[:,0]],1); q.L=q.l.sum(); q.arc=None; q.free=False    # n points into the left region
            if len(es)>1:
                P=q.P[:-1] if q.closed else q.P; A=np.c_[2*P,np.ones(len(P))]; z=np.linalg.lstsq(A,(P**2).sum(1),rcond=None)[0]; c=z[:2]; R=math.sqrt(z[2]+c@c)
                q.free=abs(np.hypot(*(P-c).T)-R).max()>1e-6*R
                if q.free and not q.closed: raise NotImplementedError('curved face with ends that is not part of a circle')
                m=(q.P[0]+q.P[1])/2; q.arc=(c,R*(1-(0 if q.free else (q.l[0]/R)**2/12)),1. if (c-m)@q.n[0]>0 else -1.)     # +1: centre on the left
                if q.free and (abs(cr(np.roll(q.t,1,0),q.t))<.25).all() and (cr(np.roll(q.t,1,0),q.t)*q.arc[2]<-1e-12).any(): raise NotImplementedError('closed curved face that is not convex')
            s.pieces.append(q)
        s.cpieces={}
        for i,q in enumerate(s.pieces):
            if not q.closed:
                for v in (q.ch[0],q.ch[-1]): s.cpieces.setdefault(v,[]).append(i)
        s.reg=[Region(s,r) for r in range(s.nb+1)]
    def where(s,X):
        o=np.zeros(len(X),int)
        for k,P in enumerate(s.B): o[inpoly(X,P)]=k+1
        return o
class Tail: pass
def ang(a,b): return math.atan2(cr(a,b),a@b)
class Region:
    def __init__(s,G,r):
        s.G=G; s.r=r; V=G.V; s.E=np.array([e for e,x in G.side.items() if x==r],int); out={}
        for k,(a,b) in enumerate(s.E): out.setdefault(a,[]).append(k)
        s.ref=[]; nxt={}
        for k,(a,b) in enumerate(s.E):
            g=V[a]-V[b]; c=[((-ang(g,V[s.E[j][1]]-V[b]))%(2*math.pi),j) for j in out[b]]; th,j=min(c) if len(c)>1 else c[0]; nxt[k]=j
            if th>math.pi+1e-7: s.ref.append((b,g/np.hypot(*g),(V[s.E[j][1]]-V[b])/np.hypot(*(V[s.E[j][1]]-V[b])),k,j))
        s.nxt=nxt; s.P0=V[s.E[:,0]]; s.P1=V[s.E[:,1]]; s.see=[i for i,q in enumerate(G.pieces) if r in q.reg]; s.sgn={i:(1. if max(G.pieces[i].reg)==r else -1.) for i in s.see}; s.T=None
    def clear(s,A,B,skip=()):
        """straight lines A-B that stay in the region; sides that touch the end B do not count"""
        ok=np.ones(len(A),bool)
        if not s.ref: return ok
        d=B-A
        for p,q in zip(s.P0,s.P1):
            e=q-p; L=np.hypot(*e); c0=cr(e,A-p)/L; c1=cr(e,B-p)/L; w=(c0>1e-11)&(c1<-1e-10)
            if not w.any(): continue
            i=np.flatnonzero(w&ok); t=c0[i]/(c0[i]-c1[i]); z=((A[i]+t[:,None]*d[i]-p)@e)/L; ok[i[(z>1e-10)&(z<L-1e-10)]]=False
        return ok
    def near(s,i,X):
        """nearest point of piece i: (point, distance jet, squared cosine jet, signed distance jet), nan where behind"""
        q=s.G.pieces[i]; sg=s.sgn[i]; n=len(X); best=np.full(n,1e300); k=np.zeros(n,int); t=np.zeros(n)
        for j in range(len(q.t)):
            y=X-q.P[j]; u=np.clip(y@q.t[j],0,q.l[j]); d=np.hypot(*(y-u[:,None]*q.t[j]).T); m=d<best-1e-13; best[m]=d[m]; k[m]=j; t[m]=u[m]
        m=len(q.t); y0=X-q.P[k]; nk=q.n[k]*sg; p=q.P[k]+t[:,None]*q.t[k]; l=np.zeros((6,n)); l[0]=np.einsum('ni,ni->n',y0,nk); l[1:3]=nk.T; sd=l.copy(); c2=con(1.,n); atv=(t<=1e-13)|(t>=q.l[k]-1e-13); y=X-p
        end=np.zeros(n,bool) if q.closed else (((k==0)&(t<=1e-13))|((k==m-1)&(t>=q.l[k]-1e-13))); on=l[0]>=-1e-12
        cv=atv&(np.hypot(*y.T)>1e-13)
        if cv.any():
            R=rad(y[cv]); l[:,cv]=R; e=end[cv]; c=np.zeros((6,cv.sum())); c[0]=np.einsum('ni,ni->n',y[cv],nk[cv]); c[1:3]=nk[cv].T; r2=mul(R,R); c=mul(mul(c,c),inv(r2)); f=c2[:,cv]; f[:,e]=c[:,e]; c2[:,cv]=f
        if q.arc and q.free and q.arc[2]*sg>0:                               # seen from the hollow side, no circle: 1 / the wall potential of the frozen form, smooth everywhere
            import zpot_kern as kn
            m=len(q.t); F=kn.faces(np.ascontiguousarray(X),np.c_[q.P[:-1],q.t],2*np.arange(m),np.ones(m,np.int64),np.stack([0*q.l,q.l],1).ravel(),2*m).sum(0)[:6]*np.array([1.,1,1,2,1,2])[:,None]; w=inv(F); return p,w,con(1.,n),w,np.ones(n,bool)
        if q.arc and q.arc[2]*sg>0:                                          # seen from the hollow side: the true circle
            c,Rr,_=q.arc; m_=np.ones(n,bool)
            if not q.closed:                                                 # beyond its ends: the end point, against the normal of the true circle
                mid=q.P[len(q.P)//2]-c if len(q.P)%2 else (q.P[len(q.P)//2]+q.P[len(q.P)//2-1])/2-c; e0,e1=q.P[0]-c,q.P[-1]-c; half=abs(ang(mid,e0)); z=X-c; m_=abs(np.arctan2(cr(np.repeat(mid[None],n,0),z),z@mid))<half; i0=np.hypot(*(X-q.P[0]).T)<np.hypot(*(X-q.P[-1]).T); b=~m_; pe=np.where(i0[:,None],q.P[0],q.P[-1]); ne=-(pe-c)/np.hypot(*(pe-c).T)[:,None]; y=X-pe; p=np.where(b[:,None],pe,p)
                if b.any(): l[:,b]=rad(y[b]); C=np.zeros((6,b.sum())); C[0]=np.einsum('ni,ni->n',y[b],ne[b]); C[1:3]=ne[b].T; c2[:,b]=mul(mul(C,C),inv(mul(l[:,b],l[:,b]))); on=on.copy(); on[b]=C[0]>0; sd[:,b]=C
            c2[:,m_]=con(1.,m_.sum()); r=rad(X[m_]-c); w=(comp((Rr*Rr-r[0]**2)/2/Rr,-r[0]/Rr,-1/Rr+0*r[0],r) if q.closed else comp(Rr-r[0],-1+0*r[0],0*r[0],r)); wn=w[0]>-1e-3*Rr; w[0]=np.maximum(w[0],0); l[:,m_]=w; sd[:,m_]=w; on=on.copy(); on[m_]=wn; l[0,~on]=1e9
        elif q.arc: m_=~end; sd[:,m_]=l[:,m_]
        l[0]=np.maximum(l[0],0); return p,l,c2,sd,on&(c2[0]>0)
    def tails(s):
        G,V,D=s.G,s.G.V,s.G.D; s.T=[]; 
        if not s.ref: return
        C=np.array([V[c[0]] for c in s.ref]); n=len(C)
        def orient(k,o):
            a=[cr(o,s.ref[k][1]),cr(o,s.ref[k][2])]
            if min(a)>-1e-9: return 1
            if max(a)<1e-9: return -1
        work=[]
        for i in s.see:
            q=G.pieces[i]; p,l,c2,_,on=s.near(i,C); ok=(l[0]<D)&(l[0]>1e-9); ok&=s.clear(C,p)&s.clear(p+1e-7*(C-p),C)
            for k in np.flatnonzero(ok):
                if s.ref[k][0] in q.ch: continue
                o=(p[k]-C[k])/l[0][k]; g=orient(k,o)
                if g is None: continue
                t=Tail(); t.k=k; t.e=i; t.o=o; t.g=g; t.L=l[0][k]; t.path=[C[k],p[k]]; work.append(t)
        vis={}
        for k in range(n):
            d=np.hypot(*(C-C[k]).T); j=np.flatnonzero((d>1e-9)&(d<D)); A=np.repeat(C[[k]],len(j),0); m=(A+C[j])/2; adj=np.array([s.ref[k][4]==s.ref[x][3] or s.ref[x][4]==s.ref[k][3] for x in j],bool); ok=s.clear(A,C[j])&s.clear(C[j],A)
            inside=(G.where(m)==s.r)&(inpoly(m,G.room)) if len(j) else np.zeros(0,bool); vis[k]=[(int(x),bool(a)) for x,a,b,c in zip(j,adj,ok,inside) if a or (b and c)]
        while work:
            t=work.pop(); s.T.append(t); assert len(s.T)<200000
            for k,adj in vis[t.k]:
                o=C[t.k]-C[k]; L=np.hypot(*o); o=o/L; a=t.g*ang(o,t.o)
                if L+t.L>=D or a<1e-9: continue
                if orient(t.k,o)!=t.g or orient(k,o) is None: continue
                u=Tail(); u.k=k; u.e=t.e; u.o=o; u.g=orient(k,o); u.L=L+t.L; u.path=[C[k]]+t.path; work.append(u)
        s.byc={}
        for t in s.T: s.byc.setdefault(t.k,[]).append(t)
    def sight(s,X):
        """all that is seen: list of dict(e, i (points), l, w (jets of the weight x own length), path from the first bend on)"""
        if s.T is None: s.tails()                                            # only where some outline moves softly
        D=s.G.D; O=[]; hi={}                                                 # seen: (height over the face / path length)^2 x (1 - l/D)^2 / l
        for i in s.see:
            p,l,c2,sd,on=s.near(i,X); hi[i]=sd; j=np.flatnonzero(on&(l[0]<D)); 
            if len(j): j=j[s.clear(X[j],p[j])]
            q=s.G.pieces[i]
            if q.arc and q.arc[2]*s.sgn[i]>0 and not q.closed: D_=min(D,q.arc[1]); j=j[l[0][j]<D_]     # from its hollow side a round face is seen up to its centre
            else: D_=D
            if len(j): f=con(1.,len(j))-l[:,j]/D_; O.append(dict(e=i,i=j,l=l[:,j],w=mul(mul(f,f),c2[:,j]),p=p[j],tail=None))
        for k,(c,g1,g2,_,_) in enumerate(s.ref):
            if k not in getattr(s,'byc',{}): continue
            y=X-s.G.V[c]; d=-y; r=np.hypot(*y.T); a,b=cr(d,g1),cr(d,g2); tl=1e-12
            for g in (1,-1):
                T=[t for t in s.byc[k] if t.g==g]
                if not T: continue
                j=np.flatnonzero((a*g>=-tl)&(b*g>=-tl)&(r<D)&(r>1e-12))
                if not len(j): continue
                j=j[s.clear(X[j],np.repeat(s.G.V[[c]],len(j),0))]
                for t in T:
                    tu=g*np.arctan2(cr(d[j],t.o),d[j]@t.o); m=(tu>=0)&(r[j]+t.L<D)&(hi[t.e][0,j]>0)
                    if not m.any(): continue
                    q=j[m]; R=rad(y[q]); l=R.copy(); l[0]+=t.L
                    f=con(1.,len(q))-l/D; z=mul(hi[t.e][:,q],inv(l)); w=mul(mul(f,f),mul(z,z)); O.append(dict(e=t.e,i=q,l=l,w=w,p=None,tail=t))
        return O
    def shares(s,X,gap=0):
        """shares H of every sight (cubic, all add to 1 with the open one), and 1 - sum r^2"""
        n=len(X); D=s.G.D; O=s.sight(X); lm=np.full(n,1e300); Ln=con(1.,n); who=np.full(n,-1)
        for k,o in enumerate(O): m=o['l'][0]<lm[o['i']]; j=o['i'][m]; lm[j]=o['l'][0][m]; Ln[:,j]=o['l'][:,m]; who[j]=k
        many={}
        for k,o in enumerate(O):
            m=who[o['i']]==k; z=mul(o['w'],mul(Ln[:,o['i']],inv(np.where(np.arange(6)[:,None]==0,np.maximum(o['l'],1e-300),o['l'])))); o['a']=np.where(m,o['w'],z); o['one']=None; many.setdefault(o['e'],[]).append(o)
        for e,l in many.items():
            if len(l)<2: continue
            T=np.zeros((6,n))
            for o in l: T[:,o['i']]+=o['a']
            for o in l: t=T[:,o['i']]; ok=o['a'][0]>1e-200; z=np.zeros_like(t); z[:,ok]=mul(o['a'][:,ok],inv(t[:,ok])); o['one']=z; o['a']=mul(o['a'],z)
        S=Ln/D
        for o in O: S[:,o['i']]+=o['a']
        Si=inv(S); h=lambda r: comp(3*r[0]**2-2*r[0]**3,6*r[0]-6*r[0]**2,6-12*r[0],r); H0=h(mul(Ln/D,Si)); N=H0.copy(); fr=con(1.,n)
        for o in O: r=mul(o['a'],Si[:,o['i']]); o['H']=h(r); N[:,o['i']]+=o['H']; fr[:,o['i']]-=mul(r,r)
        Ni=inv(N); s.kap=None
        if gap:                                                             # one over the gap between faces that do not meet: sum over pairs of r x weight
            s.kap=np.zeros((6,n)); L=np.zeros((len(O),n))+1e300
            for k,o in enumerate(O): L[k,o['i']]=o['l'][0]
            full=lambda o,z: (lambda f: (f.__setitem__((slice(None),o['i']),z),f)[1])(np.zeros((6,n)))
            for o in O: z=mul(o['w'],inv(np.where(np.arange(6)[:,None]==0,np.maximum(o['l'],1e-300),o['l']))); z=z if o['one'] is None else mul(z,o['one']); o['u']=full(o,np.where(o['l'][0]>1e-9,z,0)); o['r']=full(o,mul(o['a'],Si[:,o['i']]))
            for k in range(len(O)):
                for j in range(k):
                    a,b=O[k]['e'],O[j]['e']
                    if a==b or set(s.G.pieces[a].ch)&set(s.G.pieces[b].ch): continue
                    m=(L[k]<1e299)&(L[j]<1e299)
                    if m.any(): q=L[k][m]<L[j][m]; s.kap[:,m]+=mul(np.where(q,O[k]['r'][:,m],O[j]['r'][:,m]),np.where(q,O[j]['u'][:,m],O[k]['u'][:,m]))
        for o in O: o['H']=mul(o['H'],Ni[:,o['i']])
        return O,mul(H0,Ni),fr
