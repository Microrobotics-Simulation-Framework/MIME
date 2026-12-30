"""3a, 3b: one outer corner of 90 degrees at the origin (body: x<0,y<0), exact Stokes flow r^lam f(theta) with the body at rest.
form = (1 - share) room + P lattice. Missed energy of the best fit; what happens when points go closer to the tip."""
import numpy as np,sys
from face import *
from scipy.optimize import brentq
from scipy.interpolate import BSpline
def out(*a): print(*a,flush=True)
A0=3*np.pi/4
def mode(sym):
    C=(np.cos,np.sin) if sym else (np.sin,np.cos)
    def M(l): return np.array([[C[0](l*A0),C[0]((l-2)*A0)],[(-1 if sym else 1)*l*C[1](l*A0),(-1 if sym else 1)*(l-2)*C[1]((l-2)*A0)]])
    ls=np.linspace(1.05,1.99,200); d=[np.linalg.det(M(l)) for l in ls]
    i=[i for i in range(199) if d[i]*d[i+1]<0][0]; l=brentq(lambda z:np.linalg.det(M(z)),ls[i],ls[i+1]); m=M(l); c=np.array([m[0,1],-m[0,0]]); c/=abs(c).max()
    def f(t,k):
        r=0
        for ci,q in zip(c,(l,l-2)):
            r=r+ci*q**k*(C[0](q*t+k*np.pi/2))      # d/dt cos = cos(+pi/2), same for sin
        return r
    return l,f
def spl(x,h,lo=-1.,hi=1.):
    n=int(round((hi-lo)/h)); kn=lo+h*np.arange(-3,n+4); N=n+3; out=[]
    for d in range(3):
        B=np.zeros((len(x),N))
        for i in range(N):
            c=np.zeros(N); c[i]=1; s=BSpline(kn,c,3,extrapolate=False); B[:,i]=np.nan_to_num((s.derivative(d) if d else s)(x))
        out.append(B)
    return out
def strain_prod(j,x,h,sel=True):
    """j[6,n] multiplier jets times tensor splines of cell h -> [k,2,n]"""
    X,Y=spl(x[:,0],h),spl(x[:,1],h); L=[]
    use=[(a,b) for a in range(X[0].shape[1]) for b in range(Y[0].shape[1])]
    a=np.array([u[0] for u in use]);b=np.array([u[1] for u in use])
    v,vx,vy,xx,xy,yy=X[0][:,a]*Y[0][:,b],X[1][:,a]*Y[0][:,b],X[0][:,a]*Y[1][:,b],X[2][:,a]*Y[0][:,b],X[1][:,a]*Y[1][:,b],X[0][:,a]*Y[2][:,b]
    J=[q[:,None] for q in j]
    e1=(J[3]-J[5])*v+2*J[1]*vx-2*J[2]*vy+J[0]*(xx-yy); e2=2*(J[4]*v+J[1]*vy+J[2]*vx+J[0]*xy)
    F=np.stack([e1.T,e2.T],1); return F[(abs(F).max((1,2))>0)]
class Pol:
    def __init__(s,rmin,nth=4):
        e=[rmin]; 
        while e[-1]<.12: e.append(min(e[-1]*2,.125))
        re=np.concatenate([e,np.linspace(.125,1,15)[1:]]); z,w=G(6); r=((re[1:]+re[:-1])/2)[:,None]+((re[1:]-re[:-1])/2)[:,None]*z; wr=((re[1:]-re[:-1])/2)[:,None]*w
        g=np.array([0,.03,.12,.35,.7,1.])*np.pi/2; te=np.concatenate([g,np.pi-np.array([.65,.35,0])*0-np.pi/2+np.array([.33,.67,1.])*np.pi/2,3*np.pi/2-g[::-1][1:]]) 
        te=np.unique(np.round(te,14)); z,w=G(8); t=((te[1:]+te[:-1])/2)[:,None]+((te[1:]-te[:-1])/2)[:,None]*z; wt=((te[1:]-te[:-1])/2)[:,None]*w
        R,T=np.meshgrid(r.ravel(),t.ravel(),indexing='ij'); s.r,s.t=R.ravel(),T.ravel(); s.w=np.outer(wr.ravel(),wt.ravel()).ravel()*s.r; s.th=s.t-A0   # t from face x=0,y<0
        a=s.t-np.pi/2; s.x=np.c_[s.r*np.cos(a),s.r*np.sin(a)]; s.ang=a+0
        s.d=np.where(s.t<np.pi/2,s.r*np.sin(s.t),np.where(s.t>np.pi,s.r*np.sin(3*np.pi/2-s.t),s.r)); s.bis=np.pi/4
    def truth(s,m):
        l,f=m; ph=s.th; t=ph+np.pi/4; pr=(l*(l-1)-l)*f(ph,0)-f(ph,2); ps=2*(l-1)*f(ph,1); g=s.r**(l-2); return np.array([pr*np.cos(2*t)-ps*np.sin(2*t),pr*np.sin(2*t)+ps*np.cos(2*t)])*g
box=[Side((-2,0),(0,0),0),Side((0,0),(0,-2),0),Side((0,-2),(-2,-2),0),Side((-2,-2),(-2,0),0)]
def lat_mean(x,sides):
    I=0
    for s in sides:
        d=x-s.p0; u=d@s.T; tau=d@s.n; us=np.clip(u,0,s.L); de=np.hypot(tau,u-us)
        for e in (0.,s.L):
            vm=np.arcsinh(abs(e-us)/de); 
            for i in range(6):
                z,w=G(10); v=vm[:,None]*((i+.5)/6+z/12); uu=us[:,None]+np.sign(e-us+0.)[:,None]*de[:,None]*np.sinh(v); I=I+((vm/12*de)[:,None]*w*np.cosh(v)/(tau[:,None]**2+(uu-u[:,None])**2)**2).sum(1)
    return (2/np.pi*I)**(-1/3)
def rule(name,W):
    if name=='exact d' or name=='mean d':
        def f(x):
            if name=='exact d':
                X,Y=x.T; d=np.where((X>0)&(Y>0),np.hypot(X,Y),np.where(Y<=0,X,Y))
            else: d=lat_mean(x,box)
            s=np.minimum(d/W,1); return np.array([H(s),d*s*(1-s)**2])
        return f
    o={'p1':Opt(W=W),'p2':Opt(p=2,W=W),'own':Opt(p=2,own=True,W=W),'opp':Opt(p='opp',W=W)}[name]
    def f(x):
        r=[measure(c,box,1,o) for c in np.array_split(x,max(1,len(x)//4000))]; return np.vstack([np.hstack([q[0] for q in r]),np.hstack([q[1] for q in r])])
    return f
def system(P,f,h,lat=True):
    j=jets(f,P.x,np.minimum(P.d/2,2e-3*np.maximum(P.r,P.d))); m=-j[:,0]; m[0]+=1
    F=[strain_prod(m,P.x,h)]
    n0=len(F[0])
    if lat: F.append(strain_prod(j[:,1],P.x,h/2))
    F=np.concatenate(F); return F.reshape(len(F),-1).T,n0,j
def fit(A,b,sw):
    A=A*sw[:,None]; sc=np.linalg.norm(A,axis=0); c,_,rk,sv=np.linalg.lstsq(A/sc,b*sw,rcond=1e-9); return c/sc,((b*sw-A@(c/sc))**2).sum()/((b*sw)**2).sum(),sc,rk
if __name__=='__main__':
    M=[mode(True),mode(False)]; out('exponents',[round(m[0],4) for m in M]); P=Pol(6e-5); sw=np.tile(np.sqrt(P.w),2); out('points',len(P.x))
    if 'sum' in sys.argv:
        for n in ('p1','p2','own','opp'):
            for r in (.1,.01,1e-4,1e-6): t=np.radians(np.array([1,20,45,70,89.])); s=rule(n,1.)(np.c_[r*np.cos(t),r*np.sin(t)])[0]; out(n,'share at distance %g from the tip, angle 1 20 45 70 89:'%r,np.round(s,4))
    for wn,W in (('W = 1 cell',None),('W = .5',.5)):
        for h in (.5,.25,.125):
            if h>=float(sys.argv[1]):
              for n in ('exact d','mean d','p1','p2','own','opp'):
                A,n0,j=system(P,rule(n,W or h),h); r=[]
                for lt in (False,True):
                    for m in M: c,e,sc,rk=fit(A if lt else A[:,:n0],P.truth(m).ravel(),sw); r.append(100*e)
                out(f'{wn} cell {h:g} {n:8s} missed % room only: {r[0]:.3g} {r[1]:.3g} | with bubble lattice: {r[2]:.3g} {r[3]:.3g} | rank {rk} of {A.shape[1]}')
    out('== 3b points stop at r_min: fit there, then judged with points to 6e-5 (cell .25, W .25, no lattice / lattice)')
    for n in ('exact d','p1','p2'):
        if 'no3b' in sys.argv: break
        f=rule(n,.25); A,n0,_=system(P,f,.25); b=P.truth(M[0]).ravel()
        for rm in (.06,.015,.004,.001,6e-5):
            q=np.tile(P.r>rm,2); r=[]
            for lt in (False,True):
                B=A if lt else A[:,:n0]; ok=np.linalg.norm(B[q],axis=0)>0; c,e,sc,rk=fit(B[q][:,ok],b[q],sw[q]); r+=[100*e,100*(((b-B[:,ok]@c)*sw)**2).sum()/((b*sw)**2).sum()]
            one=np.linalg.norm(((A[:,:n0]*sw[:,None])[q]),axis=0).max()**2
            out(f'{n:8s} r_min {rm:g}: missed % as the solve sees it {r[0]:.3g}, judged {r[1]:.3g} | lattice {r[2]:.3g}, judged {r[3]:.3g} | largest energy of one room function {one:.3g}')
