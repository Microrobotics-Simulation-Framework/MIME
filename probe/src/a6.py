"""Card 4: right-angled bodies in a room 8 x 6, loads on the bodies. truth: C1 bicubic least-energy solve, graded. form: one smooth mean distance
per body, fade H(s), lattice profiles d s_j (1-s)^2. miss = 100 (P/P* - 1)."""
import numpy as np,sys,time
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import BSpline
from a2 import lat_mean
from a3 import axis,herm
from face import Side,H,G,jets
def out(*a): print(*a,flush=True)
def rect(x0,x1,y0,y1): return [(x0,y0),(x0,y1),(x1,y1),(x1,y0)]      # clockwise: fluid on the left
class B:
    def __init__(s,loops,inside,stiff): s.sides=[Side(l[i],l[(i+1)%len(l)],0) for l in loops for i in range(len(l))]; s.inside=inside; s.stiff=stiff
def inr(x0,x1,y0,y1): return lambda x,y:(x>x0)&(x<x1)&(y>y0)&(y<y1)
def scene(name,v,k=1e4):
    INF=np.inf
    if name in('hair','hairt'):            # one body, two arms .12 (hairt .4) thick, slot v wide, closed on the left
        t=.12 if name=='hair' else .4; a=v/2; o=a+t; L=1.2; b=B([[(-L,-o),(-L,o),(L,o),(L,a),(-L+t,a),(-L+t,-a),(L,-a),(L,-o)]],lambda x,y:inr(-L,L,-o,o)(x,y)&~inr(-L+t,L+9,-a,a)(x,y),k); b.x0=-L+t
        F=[('press',lambda i,x,y:(0*x,np.sign(y)*(abs(y)>a))),('slide',lambda i,x,y:(np.sign(y)*(abs(y)>a),0*x)),('whole',lambda i,x,y:(0*x,1+0*x))]; return [b],F,v
    if name=='rim': b=B([rect(-1,1,-v/2,v/2)],inr(-1,1,-v/2,v/2),INF); return [b],[('along',lambda i,x,y:(1+0*x,0*x)),('across',lambda i,x,y:(0*x,1+0*x)),('turn',lambda i,x,y:(-y,x))],v
    if name=='rimsoft': b=B([rect(-1,1,-v/2,v/2)],inr(-1,1,-v/2,v/2),k); return [b],[('along',lambda i,x,y:(1+0*x,0*x)),('bend',lambda i,x,y:(0*x,np.sign(abs(x)-.5)))],v
    if name=='cc': g=v/2; q=[(-1-g,-g,-1-g,-g),(g,1+g,g,1+g)]; return [B([rect(*r)],inr(*r),INF) for r in q],[('together',lambda i,x,y:((2*i-1)+0*x,(2*i-1)+0*x)),('past',lambda i,x,y:((2*i-1)+0*x,-(2*i-1)+0*x)),('turn one',lambda i,x,y:((i==0)*-(y+.5),(i==0)*(x+.5)))],v
    if name=='hole':
        r=(-.8,.8,-.6,.6); h=(-v/2,v/2,-v/3,v/3); b=B([rect(*r),rect(*h)[::-1]],lambda x,y:inr(*r)(x,y)&~inr(*h)(x,y),1e2); return [b],[('shear',lambda i,x,y:(np.sign(y),0*x)),('stretch',lambda i,x,y:(np.sign(x),0*x)),('whole',lambda i,x,y:(1+0*x,0*x))],v
    if name=='inhole':
        r=(-1.,1.,-.8,.8); h=(-.5,.5,-.4,.4); q=(-.5+v,-.5+v+.5,-.2,.2); return [B([rect(*r),rect(*h)[::-1]],lambda x,y:inr(*r)(x,y)&~inr(*h)(x,y),INF),B([rect(*q)],inr(*q),INF)],[('box away',lambda i,x,y:((i==1)*1.+0*x,0*x)),('box along',lambda i,x,y:(0*x,(i==1)*1.+0*x)),('ring',lambda i,x,y:((i==0)*1.+0*x,0*x))],v
    if name in('stack','stack0'):          # block C, gap v, thin sheet .03, gap 10 v, block A.  stack0: C taken away (control)
        t=.03; h=10*v; C=(-1,1,-v-t-.6,-v-t); S=(-1.,1.,-t,0.); A=(-1,1,h,h+.6); q=[A,S]+([C] if name=='stack' else []); return [B([rect(*r)],inr(*r),INF) for r in q],[('A up, sheet down',lambda i,x,y:(0*x,(i==0)*1.-(i==1)*(.6/t))),('A along, sheet back',lambda i,x,y:((i==0)*1.-(i==1)*(.6/t)+0*x,0*x)),('A up',lambda i,x,y:(0*x,(i==0)*1.+0*x)),('A along',lambda i,x,y:((i==0)*1.+0*x,0*x))],v
RX,RY=4.,3.
def grid(bs,sm,big):
    ex=sorted({round(float(q),9) for b in bs for s in b.sides for q in (s.p0[0],)}); ey=sorted({round(float(q),9) for b in bs for s in b.sides for q in (s.p0[1],)}); return axis(-RX,RX,ex,big,sm),axis(-RY,RY,ey,big,sm)
def elems(X,Y,ng=4):
    z,w=G(ng); z=(z+1)/2;w=w/2; i,j=np.meshgrid(np.arange(len(X)-1),np.arange(len(Y)-1),indexing='ij'); i,j=i.ravel(),j.ravel(); a,b=np.meshgrid(np.arange(ng),np.arange(ng)); a,b=a.ravel(),b.ravel()
    I,A=np.meshgrid(i,a,indexing='ij'); Jj,Bb=np.meshgrid(j,b,indexing='ij'); I,A,Jj,Bb=(q.ravel() for q in (I,A,Jj,Bb)); hx,hy=np.diff(X)[I],np.diff(Y)[Jj]; return I,Jj,z[A],z[Bb],hx,hy,np.c_[X[I]+z[A]*hx,Y[Jj]+z[Bb]*hy],w[A]*w[Bb]*hx*hy
def visc(bs,P):
    n=np.ones(len(P)); lab=np.full(len(P),-1)
    for i,b in enumerate(bs): m=b.inside(*P.T); lab[m]=i; n[m]=b.stiff if np.isfinite(b.stiff) else 0.
    return n,lab
def loads(F,P,w,lab,dy,dx,nb):             # dy, dx: sparse d/dy, d/dx of the functions. work = f.u, u = (psi_y, -psi_x)
    o=[]
    for _,f in F:
        fx=np.zeros(len(P));fy=np.zeros(len(P))
        for i in range(nb): m=lab==i; a=f(i,*P[m].T); fx[m]=a[0];fy[m]=a[1]
        o.append(dy.T@(w*fx)-dx.T@(w*fy))
    return np.array(o).T
def truth(bs,F,sm,big):
    X,Y=grid(bs,sm,big); I,J,s,t,hx,hy,P,w=elems(X,Y); n,lab=visc(bs,P); nx,ny=len(X),len(Y); hX,hY=herm(s,hx),herm(t,hy); R=[];C=[];V=[[] for _ in range(5)]; q=np.arange(len(P))
    for m in range(4):
        for k in range(4):
            R.append(q);C.append(4*((I+m//2)*ny+J+k//2)+(m%2)+2*(k%2)); 
            for l,(a,b) in enumerate(((1,0),(0,1),(2,0),(1,1),(0,2))): V[l].append(hX[a][m]*hY[b][k])
    R=np.concatenate(R);C=np.concatenate(C); D=[sp.csr_matrix((np.concatenate(v),(R,C)),shape=(len(P),4*nx*ny)) for v in V]; E1,E2=D[2]-D[4],2*D[3]; W=sp.diags(w*n); K=E1.T@W@E1+E2.T@W@E2; f=loads(F,P,w,lab,D[1],D[0],len(bs))
    # free numbers: nodes inside, rigid bodies tied
    gx,gy=np.meshgrid(X,Y,indexing='ij'); gx,gy=gx.ravel(),gy.ravel(); free=(abs(gx)<RX-1e-9)&(abs(gy)<RY-1e-9); tied=np.full(len(gx),-1); e=1e-7
    for i,b in enumerate(bs):
        if not np.isfinite(b.stiff): m=np.zeros(len(gx),bool); 
        else: continue
        for sx in (-e,e):
            for sy in (-e,e): m|=b.inside(gx+sx,gy+sy)
        tied[m]=i
    own=np.where(free&(tied<0))[0]; r=(4*own[:,None]+np.arange(4)).ravel(); R=[r];C=[np.arange(len(r))];V=[np.ones(len(r))]; nc=len(r)
    for i in np.unique(tied[tied>=0]):
        m=np.where(tied==i)[0]; x,y=gx[m],gy[m]; o=0*x+1
        for k,(a,b,c) in enumerate(((o,0*x,0*x),(y,0*x,o),(x,o,0*x),(x*x+y*y,2*x,2*y))):
            for d,z in enumerate((a,b,c)): R.append(4*m+d);C.append(np.full(len(m),nc+k));V.append(z)
        nc+=4
    T=sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(4*nx*ny,nc)); K=(T.T@K@T).tocsc(); f=T.T@f; d=1/np.sqrt(K.diagonal()); S=sp.diags(d); u=splu((S@K@S).tocsc())
    g=d[:,None]*f; z=u.solve(g); z+=u.solve(g-S@K@S@z); return g.T@z,nc
class Ln:
    def __init__(s,kn): s.t=np.asarray(kn,float); s.n=len(kn)-4; s.b=BSpline(s.t,np.eye(s.n),3,extrapolate=False); s.d=[s.b,s.b.derivative(1),s.b.derivative(2)]
    def __call__(s,x): i=np.clip(np.searchsorted(s.t,x,'right')-1,3,s.n-1)-3; I=i[:,None]+np.arange(4); return I,[np.take_along_axis(np.nan_to_num(b(x)),I,1) for b in s.d]
def tensor(lx,ly,P,j):                      # j: jets (6,n) times splines -> index, 5 arrays (x,y,xx,xy,yy)
    I,A=lx(P[:,0]);J,B_=ly(P[:,1]); m=lambda a,b:(A[a][:,:,None]*B_[b][:,None]).reshape(len(P),-1); v,vx,vy,xx,xy,yy=m(0,0),m(1,0),m(0,1),m(2,0),m(1,1),m(0,2); q=[z[:,None] for z in j]
    return (I[:,:,None]*ly.n+J[:,None]).reshape(len(P),-1),[q[0]*vx+q[1]*v,q[0]*vy+q[2]*v,q[0]*xx+2*q[1]*vx+q[3]*v,q[0]*xy+q[1]*vy+q[2]*vx+q[4]*v,q[0]*yy+2*q[2]*vy+q[5]*v]
def widths(b,c):                            # places on the outline, way to the same body's opposite face (through water or through itself)
    P=[];N=[]
    for s in b.sides: n=max(1,int(np.ceil(s.L/c))); u=(np.arange(n)+.5)/n*s.L; P.append(s.p0+u[:,None]*s.T);N.append(np.tile(s.n,(n,1)))
    P,N=np.concatenate(P),np.concatenate(N); w=np.full(len(P),np.inf)
    for s in b.sides:
        op=N@s.n<-.5; t=abs((P-s.p0)@s.n); u=(P-s.p0)@s.T; ok=op&(u>0)&(u<s.L)&(t>1e-9); w[ok]=np.minimum(w[ok],t[ok])
    return P,w
def form(bs,F,cell,sm,big,halve,scale,lays=(.25,),hb=.5,W=1.,part=None):
    h=cell; W=W*cell; hb=hb*cell; br=[]; X,Y=grid(bs,sm,big); I,J,_,_,hx,hy,P,w=elems(X,Y,5); n,lab=visc(bs,P); N=len(P); nb=len(bs)
    walls=lambda x:[x[:,0]+RX,RX-x[:,0],x[:,1]+RY,RY-x[:,1]]
    def halves(sides):                      # the outline cut in two at y = 0
        o=([],[])
        for q in sides:
            y0,y1=q.p0[1],q.p0[1]+q.L*q.T[1]
            if y0*y1<0: m=np.array([q.p0[0],0.]); e=q.p0+q.L*q.T; o[int(y0<0)].append(Side(q.p0,m,0)); o[int(y1<0)].append(Side(m,e,0))
            else: o[int(y0+y1<0)].append(q)
        return o
    if part: two=halves(bs[0].sides)
    def fields(x,i):                        # shares and profiles of body i
        if part:                            # two halves of one outline: [share 1, share 2, P1.., P2..]
            dd=[lat_mean(x,z) for z in two]; o=[]
            for a in (0,1):
                D=dd[a]; q=1-np.minimum(D/W,1)**4
                for z in [dd[1-a]]+walls(x): q=q*(1-(D/(D+z))**4)
                s=np.maximum(1-q,0)**.25; o.append(np.array([H(s),D*s*(1-s)**2]+[D*(1-q*(1-(D/(D+L*W))**4))**.25*(1-s)**2 for L in lays])*(D<W))
            return np.array([o[0][0],o[1][0],*o[0][1:],*o[1][1:]])
        d=[lat_mean(x,b.sides) for b in bs]; e=[d[k] for k in range(nb) if k!=i]+walls(x); D=d[i]; q=1-np.minimum(D/W,1)**4
        for z in e: q=q*(1-(D/(D+z))**4)
        s=np.maximum(1-q,0)**.25; r=[H(s),D*s*(1-s)**2]+[D*(1-q*(1-(D/(D+L*W))**4))**.25*(1-s)**2 for L in lays]; return np.array(r)*(D<W)
    dist=np.full(N,np.inf); wat=lab<0
    for b in bs:
        for s in b.sides: d=P-s.p0; u=np.clip(d@s.T,0,s.L); dist=np.minimum(dist,np.hypot(*(d-u[:,None]*s.T).T))
    R=[];C=[];V=[[] for _ in range(5)]; off=0; room=np.zeros((6,N)); room[0]=1
    big_=[]
    def put(rows,I,v,cost=0.):
        nonlocal off
        z=(np.abs(np.array(v)).max(0)>0).ravel(); R.append(np.repeat(rows,I.shape[1])[z]);C.append((I+off).ravel()[z]); [V[k].append(v[k].ravel()[z]) for k in range(5)]; big_.append((off,cost))
    for i,b in enumerate(bs):
        near=np.where(wat&(P[:,0]>min(s.p0[0] for s in b.sides)-1.3*W)&(P[:,0]<max(s.p0[0] for s in b.sides)+1.3*W)&(P[:,1]>min(s.p0[1] for s in b.sides)-1.3*W)&(P[:,1]<max(s.p0[1] for s in b.sides)+1.3*W))[0]; ins=np.where(lab==i)[0]
        j=np.concatenate([jets(lambda x:fields(x,i),P[q],np.minimum(dist[q]/2,2e-3*np.minimum(scale,cell))) for q in np.array_split(near,max(1,len(near)//4000))],2)   # [6,k,n]
        sh=np.zeros((6,N)); sh[:,near]=j[:,0]+(j[:,1] if part else 0); sh[0,ins]=1; up_=np.zeros((6,N)); up_[:,near]=j[:,0]; up_[0,ins[P[ins,1]>0]]=1; room-=sh; al=np.concatenate([near,ins]); x,y=P[al].T; o=0*x+1; z=0*x; S=sh[:,al]
        mo=[(o,z,z,z,z,z),(y,z,o,z,z,z),(x,o,z,z,z,z),(x*x+y*y,2*x,2*y,2*o,z,2*o)]; I=np.tile(np.arange(4),(len(al),1)); v=[[],[],[],[],[]]
        for m in mo:
            for k,t in enumerate((S[0]*m[1]+S[1]*m[0],S[0]*m[2]+S[2]*m[0],S[0]*m[3]+2*S[1]*m[1]+S[3]*m[0],S[0]*m[4]+S[1]*m[2]+S[2]*m[1]+S[4]*m[0],S[0]*m[5]+2*S[2]*m[2]+S[5]*m[0])): v[k].append(t)
        put(al,I,[np.array(t).T for t in v]); off+=4; Q,wd=widths(b,hb/64)
        for l in range(7 if halve else 1):
            c=hb/2**l; kp=wd<halve*c
            if l and not kp.any(): break
            lx,ly=(Ln((np.arange(-int(5/hb)-3,int(5/hb)+4,2.**-l)+f)*hb) for f in (.13,.29)); keep=np.ones(lx.n*ly.n,bool)
            if l: keep[:]=False; I,v=tensor(lx,ly,Q[kp],np.eye(6)[:1].T*np.ones(kp.sum())); keep[I]=True
            def lat(rows,jt,sz=1.):
                nonlocal off
                I,v=tensor(lx,ly,P[rows],jt); k=keep[I]; put(rows,I,[t*k for t in v],10/c**2*(sz if jt is not S else 1)); off+=lx.n*ly.n
            if np.isfinite(b.stiff): lat(al,S)
            for k in range(2 if part else 1,j.shape[1]): lat(near,j[:,k],(W/8)**2)
    if part:                                # the upper half's own copy, only where the body is in two pieces inside the function's reach
        x0=bs[0].x0; ly=Ln((np.arange(-int(5/hb)-3,int(5/hb)+4)+.29)*hb); lx=Ln((np.arange(-int(5/hb)-3,int(5/hb)+4)+.13)*hb) if part=='split' else Ln(np.r_[[x0]*4,x0+hb*np.arange(1,int(5/hb)+4)]); ok=lx.t[:lx.n]>=x0-1e-9
        if part=='fitted': ok[:2]=False
        al=np.concatenate([near,ins]); al=al[P[al,0]>x0]; I,v=tensor(lx,ly,P[al],up_[:,al]); k=ok[I//ly.n]; put(al,I,[t*k for t in v],10/hb**2); off+=lx.n*ly.n
    kx,ky=(np.r_[[-A]*3,np.arange(-A,A+1e-9,h),[A]*3] for A in (RX,RY)); lx,ly=Ln(kx),Ln(ky); m=np.where(abs(room).max(0)>1e-13)[0]; I,v=tensor(lx,ly,P[m],room[:,m]); a,c=I//ly.n,I%ly.n; ok=(a>1)&(a<lx.n-2)&(c>1)&(c<ly.n-2); put(m,I,[t*ok for t in v],10/h**2); off+=lx.n*ly.n
    R=np.concatenate(R);C=np.concatenate(C); use,C=np.unique(C,return_inverse=True); D=[sp.csr_matrix((np.concatenate(v),(R,C)),shape=(N,len(use))) for v in V]; wn=sp.diags(w*n); E1,E2=D[2]-D[4],2*D[3]; K=(E1.T@wn@E1+E2.T@wn@E2).toarray(); f=loads(F,P,w,lab,D[1],D[0],nb)
    st=np.array([q[0] for q in big_]); K[np.diag_indices(len(K))]+=1e-7*np.array([q[1] for q in big_])[np.searchsorted(st,use,'right')-1]   # helper: 1e-7 of what a whole function costs
    d=np.sqrt(np.diag(K)); ok=d>1e-9*d.max()*0+1e-12; K=K[np.ix_(ok,ok)]/d[ok]/d[ok][:,None]; g=f[ok]/d[ok][:,None]; ew,Z=np.linalg.eigh(K); r=[]
    for cut in (1e-11,1e-9): m=ew>cut*ew[-1]; q=Z[:,m].T@g; r.append(q.T@(q/ew[m][:,None]))
    return r[0],r[1],int(ok.sum()),N
if __name__=='__main__':
    for t in sys.argv[1:]:
        p=t.split(':'); name,v=p[0],float(p[1]); cells=[float(q) for q in p[2].split('/')]; hv=[q if q in('split','fitted') else int(q) for q in p[3].split('/')]; k=float(p[4]) if len(p)>4 else 1e4
        bs,F,g=scene(name,v,k); sc=min([g]+[{'hair':.12,'hairt':.4,'stack':.03,'stack0':.03}.get(name,1)]); sm=sc/6; t0=time.time(); T,n0=truth(bs,F,sm,.25); T2,n1=truth(bs,F,sm/2,.125); Tt=np.diag(T2); out(f'{t}: truth numbers {n1}, coarser grid off by %',np.round(100*(np.diag(T)/Tt-1),3),'%.0f s'%(time.time()-t0))
        for c in cells:
            for h in hv:
                A,A2,nf,N=form(bs,F,c,sm,min(.125,c/6),0 if isinstance(h,str) else h,sc,part=h if isinstance(h,str) else None); s=1/np.sqrt(Tt); M=np.linalg.eigvals(np.linalg.solve(T2*s*s[:,None],A*s*s[:,None])).real
                out(f'  {name} {v:g} cell {c:g} {h if isinstance(h,str) else "halved below %d cells"%h if h else "plain"}: '+', '.join(f'{l[0]} {100*(A[i,i]/Tt[i]-1):.1f}' for i,l in enumerate(F))+f' | mixtures {100*(M.min()-1):.1f} to {100*(M.max()-1):.1f} | numbers {nf}, cut 1e-9 instead moves {100*abs(np.diag(A2)/np.diag(A)-1).max():.2g} %, {time.time()-t0:.0f} s')
