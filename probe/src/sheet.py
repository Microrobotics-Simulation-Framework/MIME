"""endless soft sheet between two walls, load cos/sin along x, one wave. second code: 1-D, Taylor triples (value, slope, curvature) in y.
speed: vx = X(y) cos kx, vy = Y(y) sin kx.  curl part: psi = p(y) cos kx: vx = p' cos, vy = k p sin.  D: xx = -k X, yy = Y', xy = (X' + k Y)/2 ; div = Y' - k X"""
import numpy as np, sys
K=2*np.pi/3.6; HR=4.5; DD=2.
g,gw=np.polynomial.legendre.leggauss(8)
def quad(brk,n):
    x=[];w=[]
    for a,b in zip(brk[:-1],brk[1:]):
        t=np.linspace(0,np.pi,n+1); e=a+(b-a)*(1-np.cos(t))/2          # finer toward both faces
        for p,q in zip(e[:-1],e[1:]): x.append(p+(q-p)*(g+1)/2); w.append((q-p)/2*gw)
    return np.concatenate(x),np.concatenate(w)
mul=lambda a,b: np.stack([a[0]*b[0],a[1]*b[0]+a[0]*b[1],a[2]*b[0]+2*a[1]*b[1]+a[0]*b[2]])
def inv(a): return np.stack([1/a[0],-a[1]/a[0]**2,2*a[1]**2/a[0]**3-a[2]/a[0]**2])
def con(c,y): return np.stack([c+0*y,0*y,0*y])
def bs(y,h=1.,off=.21):
    """cubic splines, all alive in the room: (3, n, m)"""
    o=[]
    for i in range(int(np.floor((0-off)/h))-1,int(np.ceil((HR-off)/h))+2):
        t=(y-off)/h-i; a=abs(t); s=np.sign(t); u=np.maximum(2-a,0); v=np.maximum(1-a,0)
        o.append([u**3/6-4*v**3/6,s*(-u**2/2+2*v**2)/h,(u-4*v)/h**2])
    B=np.array(o).transpose(1,2,0); return B[:,:,abs(B[0]).max(0)>0]
def curl(p): return p[1],K*p[0],p[2],K*p[1]                               # X, Y, X', Y'
def energy(rows,w,mu,lam):
    X,Y,X1,Y1=rows; sq=lambda c: np.sqrt(c*w)[:,None]
    return np.concatenate([sq(mu)*K*X,sq(mu)*Y1,sq(mu/2)*(X1+K*Y),sq(lam)*(Y1-K*X)])
def solve(R,b,cut=1e-11):
    s=np.sqrt((R**2).sum(0)); ok=s>1e-12*s.max(); R=R[:,ok]/s[ok]; b=b[ok]/s[ok,None]; U,S,V=np.linalg.svd(R,full_matrices=False); k=S>np.sqrt(cut)*S[0]; c=V[k]@b/S[k,None]; return (c*c).sum(0),(~k).sum()
def case(t,gap,mu,lam,arm,n=10,h=1.,cut=1e-11,off=.21):
    y0=2.-t/2 if gap is None else gap; y1=y0+t; y,w=quad([0,y0,y1,HR],n); ins=(y>y0)&(y<y1); low=y<y0; up=y>y1
    m=np.where(ins,mu,1.); la=np.where(ins,lam or 0.,0.); lin=lambda c,s: np.stack([s*(y-c),0*y+s,0*y])
    see=dict(w0=(lin(0,1),~ins if arm=='blind' else low),w1=(lin(HR,-1),~ins if arm=='blind' else up),a=(np.where(low,lin(y0,-1),lin(y0,1)),low|ins if arm!='blind' else y>-1),b=(np.where(up,lin(y1,1),lin(y1,-1)),up|ins if arm!='blind' else y>-1))
    if arm=='one': see={k:see[k] for k in ('w0','w1')}; see={k:(v[0],y>-1) for k,v in see.items()}
    d=np.stack([np.where(on,abs(z[0]),1e9) for z,on in see.values()]); j=d.argmin(0); near=np.stack([z for z,_ in see.values()])[j,:,np.arange(len(y))].T; near=np.where(d.min(0)>1e8,con(1.,y),near)
    one=con(1.,y); S=near/DD; A={}
    for k,(z,on) in see.items():
        q=one-z/DD; q=np.where(q[0]>0,q,0); a=mul(mul(q,q),inv(np.where(z[0]==0,1e-300,z))); a=mul(a,near); same=d[list(see).index(k)]==d.min(0); a=np.where(same,mul(q,q),a)*on; A[k]=a; S=S+a
    Si=inv(S); r={k:mul(a,Si) for k,a in A.items()}; r0=mul(near/DD,Si); hc=lambda r: 3*mul(r,r)-2*mul(r,mul(r,r)); H={k:hc(v) for k,v in r.items()}; H0=hc(r0); T=inv(H0+sum(H.values())); H={k:mul(v,T) for k,v in H.items()}; H0=mul(H0,T)
    B=bs(y,h,off); f=lambda W: np.stack([W[0][:,None]*B[0],W[1][:,None]*B[0]+W[0][:,None]*B[1],W[2][:,None]*B[0]+2*W[1][:,None]*B[1]+W[0][:,None]*B[2]]); G=[f(H0)]
    if arm!='one':
        for k in 'ab': G+=[f(H[k]),f(mul(H[k],mul(see[k][0],see[k][0]))*ins)]
    if arm=='bubble': q=mul(see['a'][0],see['b'][0]); G.append(f(mul(q,q)*ins/t**4))
    P=np.concatenate(G,2); rows=list(curl(P)); free=0
    if lam:
        z=con(1.,y); ow=(z-mul(r['a'],r['a'])-mul(r['b'],r['b'])) if arm!='one' else mul(lin(y0,1),lin(y1,-1))
        ow=ow*ins; F=f(ow); O=0*F[0]; rows=[np.hstack([rows[0],F[0],O]),np.hstack([rows[1],O,F[0]]),np.hstack([rows[2],F[1],O]),np.hstack([rows[3],O,F[1]])]
    e=(y-(y0+y1)/2)/t*ins; b=np.stack([(w*e)@rows[1],(w*e)@rows[0]],1)
    return solve(energy(rows,w,m,la),b,cut)
def truth(t,gap,mu,lam,n):
    """fitted: X quadratic-free: degree 7 pieces on a graded mesh, p for kept volume (C1 Hermite of degree 7 by constraint) """
    y0=2.-t/2 if gap is None else gap; y1=y0+t; e=[]
    for a,b in ((0,y0),(y0,y1),(y1,HR)): m=max(1,int(np.ceil(n*(1 if b-a<1.5 else 2)))); e+=list(np.linspace(a,b,m+1)[:-1])
    e=np.array(e+[HR]); nel=len(e)-1; dg=5; gx,gw_=np.polynomial.legendre.leggauss(9); Lb=np.polynomial.legendre
    # psi-like unknown q with vy = K p, both speeds gain a z ; z only in the squeezable sheet (z zero on both faces). quintic Hermite p (value, slope, curvature a node, curvature free on each side)
    M=np.array([[np.polyval(np.polyder(np.eye(6)[5-j],d) if d else np.eye(6)[5-j],x) for j in range(6)] for x in (0,1) for d in (0,1,2)]); C=np.linalg.inv(M)
    nd=2*(nel+1)+2*nel; nz=(nel*4+1) if lam else 0; R=[];L=[]
    for i in range(nel):
        a,b=e[i],e[i+1]; l=b-a; x=(gx+1)/2; w=gw_/2*l; V=np.array([[np.polyval(np.polyder(np.eye(6)[5-j],d) if d else np.eye(6)[5-j],x) for j in range(6)] for d in (0,1,2)]).transpose(0,2,1)@C
        sc=np.array([1,l,l*l,1,l,l*l]); p=np.zeros((3,len(x),nd)); ix=[2*i,2*i+1,2*(nel+1)+2*i,2*i+2,2*i+3,2*(nel+1)+2*i+1]
        for d in range(3): p[d][:,ix]=V[d]*sc/l**d
        c=(a+b)/2; ins=y0<c<y1; r=list(curl(p)); y=a+l*x
        z=np.zeros((2,len(x),nz))
        if lam and ins:
            # nodal quartics
            t_=np.linspace(0,1,5); Vd=np.vander(t_,5,True); Ci=np.linalg.inv(Vd); z[0][:,4*i:4*i+5]=np.vander(x,5,True)@Ci; z[1][:,4*i:4*i+5]=np.stack([k*x**max(k-1,0) for k in range(5)],1)@Ci/l
        O=0*z[0]; r=[np.hstack([r[0],z[0],O]),np.hstack([r[1],O,z[0]]),np.hstack([r[2],z[1],O]),np.hstack([r[3],O,z[1]])]     # both speeds free inside: the volume rate may jump at a face
        o=np.ones(len(x)); R.append(energy(r,w,o*(mu if ins else 1),o*((lam or 0) if ins else 0))); E=(y-(y0+y1)/2)/t*ins; L.append(np.stack([(w*E)@r[1],(w*E)@r[0]],1))
    fix=[0,1,2*nel,2*nel+1]
    if lam:
        for q in (y0,y1): j=nd+4*int(np.argmin(abs(e-q))); fix+=[j,j+nz]
    kp=np.setdiff1d(np.arange(nd+2*nz),fix); return solve(np.concatenate(R)[:,kp],sum(L)[kp],1e-22)[0]
if __name__=='__main__':
    W={}; print('thick gap mu lam | truth agree | missing %: one-field, seeing off, rule (n=10), rule (n=16), dropped')
    for t in (1.,.2,.05):
        for gap in (None,.1,.03):
            for mu,lam in ((1.,3.),(10.,None),(.1,None)):
                a,b=truth(t,gap,mu,lam,6),truth(t,gap,mu,lam,12); R=[case(t,gap,mu,lam,k,n) for k,n in (('one',10),('blind',10),('rule',10),('rule',16))]
                for l in (0,1): print('%5.2f %5s %5.1f %4s %-5s| %.0e | '%(t,gap,mu,lam,('pinch','shear')[l],abs(a[l]/b[l]-1))+' '.join('%8.3f'%(100*(1-r[0][l]/b[l])) for r in R),R[-1][1])
