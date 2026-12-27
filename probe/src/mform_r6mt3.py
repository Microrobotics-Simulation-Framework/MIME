"""second form with faces that move on their own (R6MT3). Interface: IFACE.md of the materials test.
Each connected stuff (fluid, or the inside of one body) is one room of the frozen second form: shares H of its outlines and its 26 gap functions a cell.
flow potential = sum over outlines H x (rigid: motion + constant; soft: own field and one field a face, shared by what is seen) + gap functions + layer functions; plus an even source for a body that changes volume and a free flow inside one that can be squeezed"""
import math, os, numpy as np, scipy.linalg as sl
import zpot_kern as kn, zpot_space as zs, facebase as fb
from geom import *
E_=lambda k,d: os.environ.get('MT3_'+k,d)
OPT=dict(mix=int(E_('MIX',1)),mixk=int(E_('MIXK',0)),lev=int(E_('LEV',0)),rat=float(E_('RAT',.25)),slope=int(E_('SLOPE',1)),bend=int(E_('BEND',0)),lay=int(E_('LAY',1)),face=int(E_('FACE',1)),nq=int(E_('NQ',16)),nqo=int(E_('NQO',10)),nlow=int(E_('NLOW',10)),cut=float(E_('CUT',1e-11)),chol=int(E_('CHOL',0)),ridge=float(E_('RIDGE',1e-13)),cq=float(E_('CQ',1.)),small=float(E_('SMALL',.02)))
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
                seg.append([*V[x[0]],*V[x[1]]]); wall.append(not op[i]); nbr.append((base+(i-1)%n,base+(i+1)%n)); a,b=V[e[i-1][1]]-V[e[i-1][0]],V[x[1]]-V[x[0]]; a=a/np.hypot(*a); b=b/np.hypot(*b); near.append(a@b<0 or abs(cr(a,b))>=.25)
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
    for k,o in enumerate(O): m=who[o['i']]==k; o['a']=np.where(m,o['w'],mul(o['w'],mul(Ln[:,o['i']],inv(np.where(first,np.maximum(o['l'],1e-300),o['l']))))); many.setdefault(o['e'],[]).append(o)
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
    def __init__(s,sc,h,off): super().__init__(sc,h,off); s.rooms={}; s.a=0.
    def room(s,r):
        if r not in s.rooms: s.rooms[r]=Room(s,r)
        return s.rooms[r]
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
            for o in O: o['L']=Rm.pieceloop[o['e']]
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
                if OPT['mix']:                                          # what a face sees may bend beside it: its share x W squared
                    for e,S in byA.items():
                        for f_ in range(1+OPT['mixk']):
                            K=mul(S,B[(IW,IG)[f_]])
                            for c,mo in Mo: T_=[mo[0,0],mo[1,0],mo[0,1]]+([mo[2,0],mo[1,1],mo[0,2]] if OPT['mix']>1 else []); ix.append(s.own_(('m',r,e,f_,c),len(T_))); cols.append(times(K,np.stack(T_,2)))
                for e,S in byS.items():
                    q=G.pieces[e]
                    if OPT['bend']: ix.append(s.index(('b',e,r),I,J)); cols.append(w(mul(S,bends[e][:,p])))
                    if q.closed: F0=F1=None; K=S
                    else: F0,F1=s.ends(e,x); K=mul(S,mul(F0,F1))
                    ix.append(s.index(('f',e),I,J)); cols.append(w(K))
                    if OPT['slope']: ix.append(s.index(('t',e),I,J)); cols.append(w(mul(K,s.height(e,x))))
                    if q.closed: continue
                    for v,F,k in ((q.ch[0],F0,0),(q.ch[-1],F1,1)):
                        K=mul(S,con(1.,len(p))-F)
                        if not K.any(): continue
                        Jt=s.poly(x,v,2,3); ix.append(s.own_(('fe',e,k),Jt.shape[2])); cols.append(times(K,Jt)); c=s.corn[v]
                        if isinstance(c,tuple): i_,Jt=s.owned(c,x,{},{})
                        else: Jt=s.poly(x,v,0,fb.OPT['deg']); i_=np.arange(c,c+s.nc)
                        if len(i_): ix.append(np.array(i_,int)); cols.append(times(K,Jt))
                        for m in range(1,OPT['lev']+1):                  # the same again, closer to the corner
                            z=s.along(e,x)
                            if k: z=-z; z[0]+=q.L
                            K=mul(S,con(1.,len(p))-fb.smooth(z/(s.fade[e][k]*OPT['rat']**m)))
                            if not K.any(): break
                            Jt=s.poly(x,v,2,3); ix.append(s.own_(('fe',e,k,m),Jt.shape[2])); cols.append(times(K,Jt))
                            if not isinstance(c,tuple): Jt=s.poly(x,v,0,fb.OPT['deg']); ix.append(s.own_(('k',v,m),s.nc)); cols.append(times(K,Jt))
                P=np.concatenate(cols,2); ix=np.concatenate(ix); v=np.stack([P[2],-P[1]]); g4=np.stack([P[4],P[5],-P[3],-P[4]])
                if s.Q: ix=np.r_[ix,[c for c,_ in s.Q.values()]]; v=np.concatenate([v,np.stack([U[q][0][:,p] for q in s.Q],2)],2); g4=np.concatenate([g4,np.stack([U[q][1][:,p] for q in s.Q],2)],2)
                if r>0 and M['lam'] is not None: L=w(WK); Z=0*L[0]; ix=np.r_[ix,s.index(('u',r),I,J),s.index(('v',r),I,J)]; v=np.concatenate([v,np.stack([L[0],Z]),np.stack([Z,L[0]])],2); g4=np.concatenate([g4,np.stack([L[1],L[2],Z,Z]),np.stack([Z,Z,L[1],L[2]])],2)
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
    def solve(s,old=None): s.a=s.sc['a']; return super().solve(old)
def fan(P,n=8):
    """points inside a polygon, by its triangles"""
    import triangle
    m=triangle.triangulate(dict(vertices=P,segments=np.stack([np.arange(len(P)),(np.arange(len(P))+1)%len(P)],1)),'p'); x,w=np.polynomial.legendre.leggauss(n); x=(x+1)/2; w=w/2; a,b=np.repeat(x,n),np.tile(x,n); L=np.stack([1-a,a*(1-b),a*b],1); wq=np.repeat(w,n)*np.tile(w,n)*a*2; e=m['vertices'][m['triangles']]; A=abs(cr(e[:,1]-e[:,0],e[:,2]-e[:,0]))/2; return np.einsum('qa,tad->tqd',L,e).reshape(-1,2),(A[:,None]*wq).ravel()
bspl=fb.bspl
def solve(sc,h=1.,off=(.37,.21),old=None): return Form(sc,h,off).solve(old)
