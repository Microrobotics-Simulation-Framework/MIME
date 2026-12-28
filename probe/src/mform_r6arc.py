"""second form with faces that move on their own (R6MT3). Interface: IFACE.md of the materials test.
Each connected stuff (fluid, or the inside of one body) is one room of the frozen second form: shares H of its outlines and its 26 gap functions a cell.
flow potential = sum over outlines H x (rigid: motion + constant; soft: own field and one field a face, shared by what is seen) + gap functions + layer functions; plus an even source for a body that changes volume and a free flow inside one that can be squeezed"""
import math, os, numpy as np, scipy.linalg as sl
import zpot_kern as kn, zpot_space as zs, facebase as fb
from geom import *
from mscene import inpoly
E_=lambda k,d: os.environ.get('MT3_'+k,d)
OPT=dict(lv=int(os.environ.get('ARC_LV',3)),mdeg=int(os.environ.get('ARC_MDEG',2)),odeg=int(os.environ.get('ARC_ODEG',1)),dl=float(os.environ.get('ARC_DL',.25)),deg=int(os.environ.get('ARC_DEG',3)),odd=int(os.environ.get('ARC_ODD',1)),end=int(os.environ.get('ARC_END',1)),mix=int(E_('MIX',1)),mixk=int(E_('MIXK',1)),lev=int(E_('LEV',0)),rat=float(E_('RAT',.25)),slope=int(E_('SLOPE',1)),bend=int(E_('BEND',0)),lay=int(E_('LAY',1)),face=int(E_('FACE',1)),nq=int(E_('NQ',22)),nqo=int(E_('NQO',12)),nlow=int(E_('NLOW',10)),cut=float(E_('CUT',1e-12)),ridge=float(E_('RIDGE',1e-13)),cq=float(E_('CQ',1.)),small=float(E_('SMALL',.02)))
SEL,TF,TA,TB=zs.terms('S8'); NT=len(TF); IW=int(np.flatnonzero(SEL==0)[0]); IG=int(np.flatnonzero(SEL==9)[0]); TWO=np.array([1.,1,1,2,1,2])
class Curve: pass
class Room:
    """walls of one connected stuff, as zpot_space.Geo, for any mix of owners. curves: closed outlines, or pieces of one between open sides"""
    def __init__(s,F,r):
        G=F.G; R=G.reg[r]; V=G.V; h=F.h; s.h=h; s.r=r; pc={}; s.pieceloop={}
        for i,q in enumerate(G.pieces):
            for a,b in zip(q.ch[:-1],q.ch[1:]): pc[(min(a,b),max(a,b))]=i
        left=dict.fromkeys(range(len(R.E))); loops=[]
        while left:
            k=next(iter(left)); L=[]
            while k in left: del left[k]; L.append(k); k=R.nxt[k]
            loops.append(L)
        seg=[]; wall=[]; nbr=[]; circ=[]; near=[]; s.cur=[]; ch=[]; disc=[]
        for L in loops:
            e=[tuple(int(x) for x in R.E[k]) for k in L]; op=[G.side[x[::-1]]==-2 for x in e]; pi=[None if o else pc[(min(x),max(x))] for x,o in zip(e,op)]; own=set(F.own[i] for i in pi if i is not None)
            if len(own)==1 and next(iter(own))[0]=='rigid' and not any(op) and len(e)>60:
                P=V[[x[0] for x in e]]; c=P.mean(0); q=np.hypot(*(P-c).T)
                if np.ptp(q)<1e-6*q.mean() and len(P)==len(G.B[next(iter(own))[1]-1]):
                    circ.append([*c,q.mean()]); disc.append((next(iter(own)),pi)); continue
            base=len(seg); n=len(e)
            for i,x in enumerate(e):
                seg.append([*V[x[0]],*V[x[1]]]); wall.append(not op[i]); nbr.append((base+(i-1)%n,base+(i+1)%n)); a,b=V[e[i-1][1]]-V[e[i-1][0]],V[x[1]]-V[x[0]]; a=a/np.hypot(*a); b=b/np.hypot(*b); near.append(a@b<0 or abs(cr(a,b))>=.25 or x[0] in F.meet)
            if not any(op): ch.append((V[[x[0] for x in e]+[e[0][0]]],True,pi,None)); continue
            st=[i for i in range(n) if op[i]]
            for q,i in enumerate(st):
                j=st[(q+1)%len(st)]; m=(j-i-1)%n; ix=[(i+1+t)%n for t in range(m)]
                if m: ch.append((V[[e[i][1]]+[e[t][1] for t in ix]],False,[pi[t] for t in ix],((V[e[i][0]],V[e[i][1]]),(V[e[j][0]],V[e[j][1]]))))
        s.seg=np.array(seg,float).reshape(-1,4); s.wall=np.array(wall,bool); s.nbr=np.array(nbr,np.int64).reshape(-1,2); s.circ=np.array(circ,float).reshape(-1,3); O=zs.OPT; ell=O['ell']*h; pan=O['pan']*h
        nn=0; Fa=[]; n0=[]; nq=[]; Tn=[]
        for P,closed,pi,ends in ch:
            m=len(P)-1; X=[(P[i],P[i+1]) for i in range(m)]
            if ends:                                                     # straight on beyond an open side, for the potential only
                for w,z in enumerate(ends): t=z[1]-z[0]; t=t/np.hypot(*t); g=np.array([t[1],-t[0]])*6.; X.insert(0,(P[0]+g,P[0])) if w==0 else X.append((P[-1],P[-1]+g))
            a0=nn; arc=0.; T=[]
            for a,c in X:
                L=np.hypot(*(c-a)); q=max(1,math.ceil(L/pan-1e-9)); d=(c-a)/L; nr=np.array([-d[1],d[0]]); Fa.append([*a,*d]); n0.append(nn); nq.append(q); Tn+=[L*i/q for i in range(q+1)]
                for i in range(q+1): u=L*i/q; T.append((arc+u,a+d*max(0,u-L/q),a+d*min(L,u+L/q),nr))
                nn+=q+1; arc+=L
            A=np.array([t[0] for t in T]); lo=np.array([t[1] for t in T]); hi=np.array([t[2] for t in T]); N=np.array([t[3] for t in T]); d=abs(A[:,None]-A[None])
            if closed: d=np.minimum(d,arc-d)
            f=lambda E: np.einsum('ijk,ik->ij',E[None]-lo[:,None],N); p,q=f(lo),f(hi); h_,l_=np.maximum(p,q),np.minimum(p,q); fr=np.where(h_<1e-12,0.,np.where(l_>-1e-12,1.,h_/np.maximum(h_-l_,1e-300))); C=fr*fr.T*d*d/(d*d+ell*ell)
            c=Curve(); c.a,c.b,c.C=a0,nn,(C if C.any() else None); c.pi=pi; s.cur.append(c)
        for own,pi in disc: c=Curve(); c.a=None; c.pi=pi; s.cur.append(c)
        s.Fa=np.array(Fa,float).reshape(-1,4); s.n0=np.array(n0,np.int64); s.nq=np.array(nq,np.int64); s.Tn=np.array(Tn,float); s.nn=nn; s.bod=np.full(len(s.cur),-1,np.int64); s.cen=np.zeros((0,2))
        for k,c in enumerate(s.cur):
            for i in c.pi: s.pieceloop[i]=k
            own=set(F.own[i] for i in c.pi); c.own=None
            if len(own)==1 and next(iter(own))[0]!='soft': o=next(iter(own)); nm={F.nodeturn[v if o[0]=='wall' else (v,o[1])][0] for i in c.pi for v in G.pieces[i].ch}; assert len(nm)==1; c.own=(o,next(iter(nm)))
        # corners with the size of the gap beside them
        C=[]
        for k in range(len(s.seg)):
            if not near[k]: continue
            p=s.seg[k,:2]; o=h
            for j in range(len(s.seg)):
                if j==k or j==s.nbr[k,0] or not s.wall[j]: continue
                o=min(o,kn._d(p[0],p[1],s.seg[j])[0])
            for c in s.circ: o=min(o,abs(np.hypot(*(p-c[:2]))-c[2]))
            if o<1e-9: o=h                                                 # the outline comes back to this very point
            C.append((*p,o))
        s.corn=np.array(C,float).reshape(-1,3); x=np.r_[s.seg[:,:2],s.circ[:,:2]-s.circ[:,2:]]; y=np.r_[s.seg[:,:2],s.circ[:,:2]+s.circ[:,2:]]; s.lo=x.min(0); s.hi=y.max(0); s.segT=s.seg[:,[1,0,3,2]]; s.circT=s.circ[:,[1,0,2]]
    def shapes(s,P):
        """jets: shares (curves, 6, n), gap functions (terms, 6, n), W (6, n), W K (6, n)"""
        P=np.ascontiguousarray(P); X_=kn.faces(P,s.Fa,s.n0,s.nq,s.Tn,s.nn) if s.nn else None; n=len(P); Pc=np.empty((len(s.cur),10,n)); M=np.zeros((10,n)); q=np.empty((10,n)); tot=np.zeros((10,n)); d=0
        for k,c in enumerate(s.cur):
            if c.a is None: Pc[k]=kn.disc(P,s.circ[d]); d+=1
            else:
                X=X_[c.a:c.b]; Pc[k]=X.sum(0)
                if c.C is not None: D=np.tensordot(c.C,X,(1,0)); zs.half(X,D,M)
            if k: kn.mul(tot,Pc[k],q,10); M+=q
            tot+=Pc[k]
        H,B,W,K=kn.shapes(Pc,M,s.bod,s.cen,SEL); H=H*TWO[None,:,None]; B=B*TWO[None,:,None]; w2=B[IW]; u=np.sqrt(np.maximum(w2[0],1e-300)); W=comp(u,.5/u,-.25/u**3,w2); return H,B,W,mul(B[IG],inv(W))
    def points(s,off):
        h=s.h; q=h/4; lo=np.floor((s.lo-off)/q+1e-9).astype(int); hi=np.ceil((s.hi-off)/q-1e-9).astype(int); O=zs.OPT; o=[]
        for i in range(lo[0],hi[0]):
            for j in range(lo[1],hi[1]):
                x0=off+q*np.array([i,j]); X=kn.fill_box(x0[0],x0[1],q,s.seg,s.wall,s.nbr,s.circ,s.corn,s.segT,s.circT,O['beta'],OPT['cq'],OPT['small'],O['wmin'],40,*zs.GL,OPT['nq'],OPT['nqo'],OPT['nlow'],O['slope'],q)
                if len(X): o.append(X)
        return np.concatenate(o)
def shares(O,n,D):
    """as geom.Region.shares, for the sights of one outline alone; adds S to every sight, returns the share of the outline's own field"""
    lm=np.full(n,1e300); Ln=con(1.,n); who=np.full(n,-1)
    for k,o in enumerate(O): m=o['l'][0]<lm[o['i']]; j=o['i'][m]; lm[j]=o['l'][0][m]; Ln[:,j]=o['l'][:,m]; who[j]=k
    many={}; first=np.arange(6)[:,None]==0
    for k,o in enumerate(O): m=who[o['i']]==k; o['a']=np.where(m,o['w'],mul(o['w'],mul(Ln[:,o['i']],inv(np.where(first,np.maximum(o['l'],1e-300),o['l']))))); q=o['l'].copy(); q[0]+=o['len']; o['a']=mul(o['a'],o['len']*inv(q)); many.setdefault(o['e'],[]).append(o)
    for l in many.values():
        if len(l)<2: continue
        T=np.zeros((6,n))
        for o in l: T[:,o['i']]+=o['a']
        for o in l: t=T[:,o['i']]; ok=o['a'][0]>1e-200; z=np.zeros_like(t); z[:,ok]=mul(o['a'][:,ok],inv(t[:,ok])); o['a']=mul(o['a'],z)
    S=Ln/D
    for o in O: S[:,o['i']]+=o['a']
    Si=inv(S); c3=lambda r: comp(3*r[0]**2-2*r[0]**3,6*r[0]-6*r[0]**2,6-12*r[0],r); H0=c3(mul(Ln/D,Si)); N=H0.copy()
    for o in O: o['S']=c3(mul(o['a'],Si[:,o['i']])); N[:,o['i']]+=o['S']
    Ni=inv(N)
    for o in O: o['S']=mul(o['S'],Ni[:,o['i']])
    return mul(H0,Ni)
class Form(fb.Form):
    def __init__(s,sc,h,off): super().__init__(sc,h,off); s.rooms={}; s.a=0.; s.at_={}; s.chains(); s.meet={v for r in s.runs if not r[2] for v in r[4]}
    def room(s,r):
        if r not in s.rooms: s.rooms[r]=Room(s,r)
        return s.rooms[r]
    def chains(s):
        """outlines of one owner joined end to end, with nodes at even arc length; two runs share a node where they meet"""
        G=s.G; s.cp={}; s.runs=[]; left=set(range(len(G.pieces))); at=lambda v: G.cpieces.get(v,[])
        link=lambda v: len(at(v))==2 and s.own[at(v)[0]]==s.own[at(v)[1]]
        while left:
            e=min(left,key=lambda i: (link(G.pieces[i].ch[0]),G.pieces[i].ch[0])); r=[]; v0=G.pieces[e].ch[0]; v=v0
            while e in left:
                q=G.pieces[e]; left.discard(e); f=q.ch[0]==v; r.append((e,f)); v=q.ch[-1] if f else q.ch[0]
                if not link(v): break
                n=[i for i in at(v) if i in left]
                if not n: break
                e=n[0]
            L=sum(G.pieces[e].L for e,_ in r); cl=v==v0 and (link(v) or not at(v)); n=max(3 if cl else 1,int(math.floor(L/(OPT['dl']*s.h)+.5))); d=L/n; k=len(s.runs); u=0.; P=[]; x=[]
            for e,f in r:
                q=G.pieces[e]; s.cp[e]=(k,u if f else u+q.L,1. if f else -1.); p=q.P if f else q.P[::-1]; l=np.hypot(*np.diff(p,axis=0).T); x+=list(u+np.r_[0,np.cumsum(l)][:-1]); P+=list(p[:-1]); u+=q.L
            x.append(L); P.append(p[-1]); P=np.array(P); y=np.arange(n+1)*d
            if not cl:                                                   # closer and closer to a point where three stuffs meet: each step half the last
                g=d*.5**np.arange(OPT['lv'],0,-1); y=np.r_[0,g,y[1:-1],L-g[::-1],L] if n>1 else np.r_[0,g,L-g[-2::-1],L]
                n=len(y)-1
            Y=np.stack([np.interp(y,x,P[:,i]) for i in (0,1)],1); s.runs.append((n,d,cl,Y,(v0,v),y))
    def pause(s,e,X):
        """place along the run, in nodes: arc length that stands still at every vertex"""
        k,s0,sg=s.cp[e]; n,d,cl,Y,ve,_=s.runs[k]; q_=s.G.pieces[e]; L=q_.L; t=s.along(e,X); f=min(L/2,d); f0,f1=(1e-9*L if not cl and v in ve else f for v in (q_.ch[0],q_.ch[-1])); z=t.copy()
        def g(t,f): u=np.clip(t[0]/f,0,1); return comp(f*(2*u*u-u**3),4*u-3*u*u,np.where(t[0]>0,(4-6*u)/f,0),t)
        m=t[0]<f0; z[:,m]=g(t[:,m],f0); m=t[0]>L-f1; q=-t[:,m]; q[0]+=L; q=-g(q,f1); q[0]+=L; z[:,m]=q; z=z*sg; z[0]+=s0; return z
    def nodes(s,byA,x):
        """shares of the nodes: (all, of soft faces only, of soft faces by run end)"""
        A={}; S={}; E={}
        for e,H in byA.items():
            k=s.cp[e][0]; n,d,cl,Y,v,y=s.runs[k]; z=s.pause(e,x); on=H[0]!=0; j=np.clip(np.searchsorted(y,z[0][on]+1e-12*d,side='right')-1,0,n-1)
            for i in range(j.min(),j.max()+2):
                u=z.copy(); u[0]-=y[i]; lo=y[i]-y[i-1] if i else 1e9; hi=y[i+1]-y[i] if i<n else 1e9; u=np.where(u[0]<0,u/lo,-u/hi); u[0]+=1; K=mul(H,fb.smooth(u))
                if not K.any(): continue
                key=('n',k,i%n) if cl else ('v',v[0]) if i==0 else ('v',v[1]) if i==n else ('n',k,i)
                if not cl and not 0<=i<=n: continue
                s.at_[key]=Y[i%n if cl else i]; A[key]=A.get(key,0)+K
                if s.own[e][0]=='soft':
                    S[key]=S.get(key,0)+K
                    if key[0]=='v': q=(key,k,i); E[q]=E.get(q,0)+K
        return A,S,E
    def polyp(s,x,c,lo,hi):
        n=len(x); y=[lin(x,c,np.array(d))/s.h for d in ([1.,0],[0,1.])]; pw=[[con(1.,n)],[con(1.,n)]]
        for d in range(hi): pw[0].append(mul(pw[0][-1],y[0])); pw[1].append(mul(pw[1][-1],y[1]))
        return np.stack([mul(pw[0][i],pw[1][j]) for i in range(hi+1) for j in range(hi+1-i) if i+j>=lo],2)
    def points(s):
        P=[(s.room(r).points(s.off),r) for r in range(s.nb+1) if r==0 or not s.rigid[r]]; X=[p[:,:2] for p,_ in P]; W=[p[:,2] for p,_ in P]; R=[np.full(len(p),r) for p,r in P]
        for r in range(1,s.nb+1):
            if s.rigid[r]: x,w=fan(s.G.B[r-1]); X.append(x); W.append(w); R.append(np.full(len(x),r))
        s.ntri=0; return np.concatenate(X),np.concatenate(W),np.concatenate(R)
    def turned(s,O,X):
        """turns of each source's ray counted along the way to each sight of a wall or rigid body"""
        G=s.G; T=[]
        for o in O:
            ow=s.own[o['e']]; t={}
            if ow[0]!='soft' and s.Q:
                q=G.pieces[o['e']]; key=lambda v: v if ow[0]=='wall' else (v,ow[1])
                for b,(c,S) in s.Q.items():
                    if o['tail'] is None:
                        p=o['p']; a=G.V[q.ch[0]][None]; ref=s.nodeturn[key(q.ch[0])][1][b]
                        if q.closed or len(q.ch)>2: j=[np.hypot(*(q.P-z).T).argmin() for z in p]; a=G.V[np.array(q.ch)[j]]; ref=np.array([s.nodeturn[key(q.ch[k])][1][b] for k in j])
                        t[b]=ref+S.cross(np.broadcast_to(a,p.shape),p)+S.cross(p,X[o['i']])
                    else: P=np.array(o['tail'].path); j=np.hypot(*(q.P-P[-1]).T).argmin(); ref=s.nodeturn[key(q.ch[j])][1][b]; t[b]=ref+S.cross(q.P[[j]],P[[-1]])[0]+sum(S.cross(P[[m+1]],P[[m]])[0] for m in range(len(P)-1))+S.cross(P[:1]+0*X[o['i']],X[o['i']])
            T.append(t)
        return T
    def cells(s,X,r):
        """groups of points of one quarter cell: (points, columns, v (2, n, m), grad (4, n, m) = ux_x, ux_y, uy_x, uy_y)"""
        G=s.G; h=s.h; n=len(X); Rm=s.room(r); D=G.D; M=s.M[r] or s.sc['fluid']; soft=[c.own is None for c in Rm.cur]; O=[]; T=[]; S0={}; ps={}
        if any(soft) or (s.Q and any(c.own for c in Rm.cur)):
            O=G.reg[r].sight(X)
            for o in O: o['L']=Rm.pieceloop[o['e']]; o['len']=G.pieces[o['e']].L
            for k in range(len(Rm.cur)): S0[k]=shares([o for o in O if o['L']==k],n,D)
            if any(s.own[o['e']][0]!='soft' for o in O): ps={q:S.psi(X) for q,(c,S) in s.Q.items()}
            T=s.turned(O,X)
        U={q:S.vel(X,np.full(n,float(r==q))) for q,(c,S) in s.Q.items()}
        drag=M['k']+(s.a*M['rho'] if r==0 or s.sc['given'][r-1] is None else 0.); Lay=math.sqrt(M['mu']/drag) if drag and OPT['lay'] else None
        C=np.floor((X-s.off)/(h/4)).astype(int); _,g=np.unique(C[:,0]*100003+C[:,1],return_inverse=True); g=g.ravel(); od=np.argsort(g,kind='stable'); br=np.r_[0,np.flatnonzero(np.diff(g[od]))+1,n]
        inv_=[]
        for o in O: m=np.full(n,-1); m[o['i']]=np.arange(len(o['i'])); inv_.append(m)
        bends={}
        if OPT['bend']:
            for o in O:
                if o['e'] not in bends and s.own[o['e']][0]=='soft': sd=G.reg[r].near(o['e'],X)[3]; bends[o['e']]=mul(sd,sd)/h**2
        for a0,b0 in zip(br[:-1],br[1:]):
            for a in range(a0,b0,1500):
                b=min(a+1500,b0); p=od[a:b]; x=X[p]; i4,j4=C[p[0]]; I,J=i4//4,j4//4; H,B,Wj,WK=Rm.shapes(x); ix=[]; cols=[]; w=None; Mo=[]
                # gap functions on flat-topped cells, and the layer
                cc,N=zs.alive(x-s.off,h,i4,j4); N=N*TWO[None,:,None]
                if Lay: z=np.exp(-Wj[0]/Lay); lay=comp(Wj[0]+Lay*np.expm1(-Wj[0]/Lay),-np.expm1(-Wj[0]/Lay),z/Lay,Wj)*(2*Lay+h)/h**2
                for c,Nc in zip(cc,N):
                    ce=s.off+h*(np.array(c,float)+.5); y=[lin(x,ce,np.array(d))/h for d in ([1.,0],[0,1.])]; mo={(0,0):Nc}
                    for u in range(3):
                        for v in range(3-u):
                            if u: mo[u,v]=mul(mo[u-1,v],y[0])
                            elif v: mo[u,v]=mul(mo[u,v-1],y[1])
                    Mo.append((c,mo)); ix.append(s.own_(('z',r,c),NT)); cols.append(mul(B[TF].transpose(1,2,0),np.stack([mo[u,v] for u,v in zip(TA,TB)],2)))
                    if Lay: ix.append(s.own_(('l',r,c),3)); cols.append(mul(lay[:,:,None]*np.ones((1,1,3)),np.stack([mo[0,0],mo[1,0],mo[0,1]],2)))
                if S0 or (r>0 and M['lam'] is not None):
                    t=(x-s.off)/h-[I,J]; k=np.arange(-1,3); fx=bspl(t[:,:1]-k); fy=bspl(t[:,1:]-k); two=lambda a,b: (a[:,:,None]*b[:,None,:]).reshape(len(p),16); Bs=np.stack([two(fx[0],fy[0]),two(fx[1],fy[0])/h,two(fx[0],fy[1])/h,two(fx[2],fy[0])/h**2,two(fx[1],fy[1])/h**2,two(fx[0],fy[2])/h**2]); w=lambda H: mul(H[:,:,None]*np.ones((1,1,16)),Bs)
                times=lambda K,Jt: mul(K[:,:,None]*np.ones((1,1,Jt.shape[2])),Jt)
                for k,c in enumerate(Rm.cur):
                    if c.own: i_,Jt=s.owned(c.own,x,{},{}) if not s.Q else s.motion(c.own,x); ix.append(np.array(i_,int)); cols.append(times(H[k],Jt)) if len(i_) else ix.pop()
                    else:
                        K=mul(H[k],S0[k][:,p])
                        if K.any(): ix.append(s.index(('P',r,k),I,J)); cols.append(w(K))
                byS={}; byA={}
                for o,m,t_ in zip(O,inv_,T):
                    e=o['e']; ow=s.own[e]; c=Rm.cur[o['L']]
                    if c.own and not s.Q: continue
                    j=m[p]; ok=j>=0
                    if not ok.any(): continue
                    S=np.zeros((6,len(p))); S[:,ok]=o['S'][:,j[ok]]
                    if not S.any(): continue
                    S=mul(H[o['L']],S)
                    if not c.own: byA[e]=byA.get(e,0)+S
                    if ow[0]=='soft': byS[e]=byS.get(e,0)+S; continue
                    tn={q:np.where(ok,np.broadcast_to(v,m.max()+1)[j],0) for q,v in t_.items()}; nm=(ow,s.nodeturn[G.pieces[e].ch[0]][0]) if ow[0]=='wall' else (ow,None); i_,Jt=s.owned(nm,x,{q:v[:,p] for q,v in ps.items()},tn)
                    if c.own: Jt=Jt[:,:,-len(s.Q):]; i_=i_[-len(s.Q):]          # the motion itself stands above
                    if len(i_): ix.append(np.array(i_,int)); cols.append(times(S,Jt))
                nA,nS,nE=s.nodes(byA,x)
                if OPT['mix']:                                          # what a stretch of outline sees may bend beside it: its share x W squared
                    for y_,K in nA.items():
                        Jt=s.polyp(x,s.at_[y_],0,OPT['mdeg'])
                        for f_ in range(1+OPT['mixk']): ix.append(s.own_(('m',r,f_,y_),Jt.shape[2])); cols.append(times(mul(K,B[(IW,IG)[f_]]),Jt))
                for y_,K in nS.items():
                    c=s.corn[y_[1]] if y_[0]=='v' else None
                    if isinstance(c,tuple):
                        i_,Jt=s.owned(c,x,{},{})
                        if len(i_): ix.append(np.array(i_,int)); cols.append(times(K,Jt))
                    else: Jt=s.polyp(x,s.at_[y_],0,OPT['deg']); ix.append(s.own_(y_,Jt.shape[2])); cols.append(times(K,Jt))
                if OPT['end']:
                    for q_,K in nE.items(): Jt=s.polyp(x,s.at_[q_[0]],2,3); ix.append(s.own_(('e',)+q_,Jt.shape[2])); cols.append(times(K,Jt))
                P=np.concatenate(cols,2); ix=np.concatenate(ix); v=np.stack([P[2],-P[1]]); g4=np.stack([P[4],P[5],-P[3],-P[4]])
                if s.Q: ix=np.r_[ix,[c for c,_ in s.Q.values()]]; v=np.concatenate([v,np.stack([U[q][0][:,p] for q in s.Q],2)],2); g4=np.concatenate([g4,np.stack([U[q][1][:,p] for q in s.Q],2)],2)
                if r>0 and M['lam'] is not None: L=w(WK); Z=0*L[0]; ix=np.r_[ix,s.index(('u',r),I,J),s.index(('v',r),I,J)]; v=np.concatenate([v,np.stack([L[0],Z]),np.stack([Z,L[0]])],2); g4=np.concatenate([g4,np.stack([L[1],L[2],Z,Z]),np.stack([Z,Z,L[1],L[2]])],2)
                if r>0 and M['lam'] is not None and OPT['odd'] and nA:  # the same profile, one side of the outline against the other
                    L=np.concatenate([times(mul(WK,K),s.polyp(x,s.at_[q_],0,OPT['odeg'])) for q_,K in nA.items()],2); Z=0*L[0]; m_=L.shape[2]//len(nA); ix=np.concatenate([ix]+[s.own_((a_,r,q_),m_) for a_ in 'UV' for q_ in nA]); v=np.concatenate([v,np.stack([L[0],Z]),np.stack([Z,L[0]])],2); g4=np.concatenate([g4,np.stack([L[1],L[2],Z,Z]),np.stack([Z,Z,L[1],L[2]])],2)
                u,iv=np.unique(ix,return_inverse=True)
                if len(u)<len(ix): E=np.zeros((len(ix),len(u))); E[np.arange(len(ix)),iv]=1; v=v@E; g4=g4@E; ix=u
                yield p,ix,v,g4
    def height(s,e,X):
        """a smooth function that rises across face e like the distance to it (in cells); one formula on both sides"""
        q=s.G.pieces[e]
        if q.arc is None: return lin(X,q.P[0],q.n[0])/s.h
        c,R,_=q.arc; x=lin(X,c,np.array([1.,0.])); y=lin(X,c,np.array([0.,1.])); z=mul(x,x)+mul(y,y); z[0]-=R*R; return z/(2*R*s.h)
    def motion(s,o,X):
        q,s.Q=s.Q,{}
        try: return s.owned(o,X,{},{})
        finally: s.Q=q
    def basis(s,N,Rb):
        """the gap functions of one cell made orthonormal among themselves, from square roots, with the frozen form's ridge"""
        a=np.array(sorted(v for k,v in s.lat.items() if k[0]=='z' and v<N),int); s.at=a; T=[[] for _ in a]; pos=np.full(N,-1); pos[a]=np.arange(len(a)); s.Bz=np.zeros((len(a),NT,NT))
        for ix,A in Rb:
            j=np.flatnonzero(pos[ix]>=0)
            for q in j: z=pos[ix[q]]; T[z].append(A[:,q:q+NT])
        s.pos=pos; I=np.eye(NT)
        for z,L in enumerate(T): A=np.vstack(L); d=np.sqrt((A*A).sum(0)); d[d==0]=1.; R=np.linalg.qr(np.vstack([A/d,math.sqrt(OPT['ridge'])*I]),mode='r'); s.Bz[z]=sl.solve_triangular(R,I,check_finite=False)/d[:,None]
    def right(s,A,ix):
        A=A.copy()
        for q in np.flatnonzero(s.pos[ix]>=0): A[:,q:q+NT]=A[:,q:q+NT]@s.Bz[s.pos[ix[q]]]
        return A
    def B(s,X,transposed):
        X=X.copy()
        for z,a in enumerate(s.at): X[a:a+NT]=(s.Bz[z].T if transposed else s.Bz[z])@X[a:a+NT]
        return X
    def apply(s,Rb,x):
        y=np.zeros_like(x)
        for ix,A in Rb: y[ix]+=A.T@(A@x[ix])
        return y
    def solve(s,old=None):
        s.a=s.sc['a']
        sc=s.sc; X,W,R=s.points(); s.npts=len(X); L=sc['loads']; m=len(L); a=sc['a']; mats=[sc['fluid']]+s.M[1:]; giv=[None]+list(sc['given']); w0=old.flow(X)[-1] if (old is not None and a) else None; nl=any(x['n']!=1 for x in mats); recs=[]; s.store=[]; Rb=[]
        lf=lambda l,Y: np.array(l['f0'])+(Y-np.array(l['c']))@np.array(l['A']).T
        F={}; tr=lambda A: A if len(A)<=A.shape[1] else np.linalg.qr(A,mode='r')
        def add(ix,f,col): np.add.at(F.setdefault(col,np.zeros(60000)),ix,f)
        for r in range(s.nb+1):
            j=np.flatnonzero(R==r); M=mats[r]; ar=a*M['rho'] if giv[r] is None else 0.
            if s.rigid[r]:
                ix,v=s.rig(X[j],r); w=W[j]
                if ar: Rb.append((ix,tr(np.concatenate([v[0],v[1]])*np.sqrt(np.tile(w,2)*ar)[:,None])))
                for c,l in list(enumerate(L))+[(m,l) for l in sc['drive']]:
                    if l.get('body')==r-1: add(ix,np.einsum('dni,nd,n->i',v,lf(l,X[j]),w),c)
                if ar and w0 is not None: add(ix,ar*np.einsum('dni,nd,n->i',v,w0[j],w),m)
                continue
            for c0 in range(0,len(j),40000):
                jj=j[c0:c0+40000]
                for p,ix,v,g in s.cells(X[jj],r):
                    q=jj[p]; w=W[q]; S=np.concatenate([g[0],g[3],(g[1]+g[2])/math.sqrt(2)]); sw=np.sqrt(np.tile(2*w,3)*1.)[:,None]; S=S*sw; A=[]
                    if nl: s.store.append((ix,S,M,w))
                    else: A.append(math.sqrt(M['mu'])*S)
                    c=M['k']+ar
                    if c: V=np.concatenate([v[0],v[1]])*np.sqrt(np.tile(w,2)*c)[:,None]; A.append(V)
                    if M['lam'] is not None and r: d=(g[0]+g[3])*np.sqrt(w*M['lam'])[:,None]; A.append(d); add(ix,M['rate']*M['lam']*((g[0]+g[3]).T@w),m)
                    if A: Rb.append((ix,tr(np.concatenate(A))))
                    for c,l in list(enumerate(L))+[(m,l) for l in sc['drive']]:
                        if l.get('body')==r-1: add(ix,np.einsum('dni,nd,n->i',v,lf(l,X[q]),w),c)
                    if ar and w0 is not None: add(ix,ar*np.einsum('dni,nd,n->i',v,w0[q],w),m)
        x,w=np.polynomial.legendre.leggauss(6)
        for c,l in enumerate(L):
            if 'side' in l:
                a0=s.G.room[l['side']]; t=np.roll(s.G.room,-1,0)[l['side']]-a0; n=40; u=((np.arange(n)[:,None]+(x+1)/2)/n).ravel(); wt=np.tile(w/2/n,n); ni=np.array([-t[1],t[0]]); Y=a0+u[:,None]*t+1e-9*ni
                for p,ix,v,g in s.cells(Y,0): k=ix<s.ng; add(ix[k],l['p']*np.einsum('dni,d,n->i',v[:,:,k],ni,wt[p]),c)      # every other function is zero at both ends of the side: no net flow, exactly
        N=s.ncol; Fm=np.zeros((N,m+1))
        for c,f in F.items(): Fm[:,c]=f[:N]
        s.basis(N,Rb+[(ix,S*math.sqrt(M['mu'])) for ix,S,M,_ in s.store]); Fm=s.B(Fm,True); Rb=[(ix,s.right(A,ix)) for ix,A in Rb]; s.store=[(ix,s.right(S,ix),M,w) for ix,S,M,w in s.store]
        K0=np.zeros((N,N))
        for ix,A in Rb: K0[np.ix_(ix,ix)]+=A.T@A
        x0=np.zeros(N); pres=[]
        for k,(c,_) in s.Q.items():
            if mats[k]['lam'] is None: x0[c]=mats[k]['rate']*s.Q[k][1].A; pres.append(c)
        for k,c in s.rg.items():
            if giv[k] is not None: x0[c:c+3]=giv[k]; pres+=[c,c+1,c+2]
        free=np.setdiff1d(np.arange(N),pres); fq=[c for c,_ in s.Q.values() if c not in pres]; s.told=pres
        if fq and not sc['open']:                                     # closed room: changes of volume add to nothing
            s0=-sum(x0[c] for c,_ in s.Q.values()); x0[fq[0]]=s0; free=free[free!=fq[0]]; T=np.eye(N)[:,free]
            for c in fq[1:]: T[fq[0],np.flatnonzero(T[c]==1)]=-1
        else: T=None
        def lin_(K,F_,last,app=None):
            k=K[np.ix_(free,free)] if T is None else T.T@K@T; b=F_-(K@x0)[:,None]*last; b=b[free] if T is None else T.T@b; d=np.sqrt(np.diag(k).clip(0)); ok=d>1e-9*d.max(); d=1/d[ok]; k=k[np.ix_(ok,ok)]*d*d[:,None]; k[np.diag_indices(len(k))]+=OPT['cut']; c=sl.cho_factor(k,lower=True,overwrite_a=True,check_finite=False); s.drop=int((~ok).sum()); z=np.zeros((len(ok),b.shape[1])); full=lambda q: (lambda u: (u.__setitem__(free,q),u)[1])(np.zeros((N,q.shape[1]))) if T is None else T@q; down=lambda q: q[free] if T is None else T.T@q; app=app or (lambda x: K@x)
            for _ in range(4): z[ok]+=d[:,None]*sl.cho_solve(c,(b-down(app(full(z))))[ok]*d[:,None],check_finite=False)      # a small ridge in the factor only, corrected through the square roots
            o=np.zeros((N,b.shape[1])); o[free]=z
            if T is not None: o=T@z
            return o+x0[:,None]*last
        last=np.zeros(m+1); last[m]=1
        app=lambda x: s.apply(Rb,x)
        if not nl: Z=lin_(K0,Fm,last,app); Ks=K0
        else:
            Z=np.zeros((N,m+1)); s.it=0
            for c in range(m+1):
                if c==m and not (abs(x0).any() or abs(Fm[:,m]).any()): continue
                z=None
                for it in range(60):
                    K=K0.copy()
                    for ix,S,M,wt in s.store:
                        if z is None: mu=M['mu']*np.ones(len(S)//3)
                        else: e=(S@z[ix]).reshape(3,-1); mu=M['mu']*(1+(e**2).sum(0)/wt/M['g0']**2)**((M['n']-1)/2) if M['n']!=1 else M['mu']*np.ones(len(S)//3)
                        A=S*np.sqrt(np.tile(mu,3))[:,None]; K[np.ix_(ix,ix)]+=A.T@A
                    zn=lin_(K,Fm[:,[c]],last[[c]])[:,0]; dz=1 if z is None else abs(zn-z).max()/abs(zn).max(); z=zn
                    if os.environ.get('MT3_SAY'): print(it,dz)
                    if dz<1e-6: break
                Z[:,c]=z; Ks=K; s.it=max(s.it,it)
        s.Z=s.B(Z,False); z=Z[:,m]; o=fb.Answer(); o.P=Fm[:,:m].T@Z[:,:m]; con_=sum(mats[k]['lam']*mats[k]['rate']**2*s.Q[k][1].A for k in s.Q if mats[k]['lam'] is not None); lr=np.zeros(N)
        fd=Fm[:,m]; o.W=float(z@(Ks@z))
        if con_ or w0 is not None or sc['drive']:                    # W = z'Kz - z'(rate and old-flow parts) - rate part + const: split the right side
            o.W=None
        o.F=np.zeros((s.nb,3)); q=Ks@z-fd
        for k,c in s.rg.items():
            if giv[k] is not None: o.F[k-1]=q[c:c+3]
        if o.W is None:
            dr=np.zeros(N)
            for l in sc['drive']:
                r=l['body']+1; j=np.flatnonzero(R==r)
                if s.rigid[r]: ix,v=s.rig(X[j],r); np.add.at(dr,ix,np.einsum('dni,nd,n->i',v,lf(l,X[j]),W[j])); continue
                for p,ix,v,g in s.cells(X[j],r): np.add.at(dr,ix,np.einsum('dni,nd,n->i',v,lf(l,X[j][p]),W[j][p]))
            dr=s.B(dr[:,None],True)[:,0]; rt=fd-dr; ro=np.zeros(N)
            if con_:                                                  # rate part alone, twice in the square
                for k in s.Q:
                    if mats[k]['lam'] is None: continue
                    j=np.flatnonzero(R==k)
                    for p,ix,v,g in s.cells(X[j],k): np.add.at(ro,ix,mats[k]['lam']*mats[k]['rate']*((g[0]+g[3]).T@W[j][p]))
                ro=s.B(ro[:,None],True)[:,0]
            o.W=float(z@(Ks@z)-z@rt-z@ro+con_)
        o.flow=s.flow; o.form=s; o.info=dict(unknowns=N,dropped=s.drop,points=s.npts,triangles=s.ntri,stored=N*N); return o
def fan(P,n=8):
    """points inside a polygon, by its triangles"""
    import triangle
    m=triangle.triangulate(dict(vertices=P,segments=np.stack([np.arange(len(P)),(np.arange(len(P))+1)%len(P)],1)),'p'); x,w=np.polynomial.legendre.leggauss(n); x=(x+1)/2; w=w/2; a,b=np.repeat(x,n),np.tile(x,n); L=np.stack([1-a,a*(1-b),a*b],1); wq=np.repeat(w,n)*np.tile(w,n)*a*2; e=m['vertices'][m['triangles']]; A=abs(cr(e[:,1]-e[:,0],e[:,2]-e[:,0]))/2; return np.einsum('qa,tad->tqd',L,e).reshape(-1,2),(A[:,None]*wq).ravel()
bspl=fb.bspl
def solve(sc,h=1.,off=(.37,.21),old=None): return Form(sc,h,off).solve(old)
