"""Scenes and loads."""
import numpy as np, tr, sx
C0=(.5137,.4941); R0=.46
def layerbreaks(ts,te,fin):
    """breaks in s: geometric to the ends flagged"""
    a=[0.,1.]; 
    if fin[0]: a+=[2.**-i for i in range(1,fin[0]+1)]
    if fin[1]: a+=[1-2.**-i for i in range(1,fin[1]+1)]
    return np.unique(a)
def tgrade(nt,cs=(),dmin=None):
    b=list(np.arange(nt+1)/nt)
    for c in cs:
        d=dmin
        while d<.5/nt*1.9: b+=[(c-d),(c+d)]; d*=2.2
    b=np.unique(np.round([x for x in b if 0<=x<=1],14)); return b[np.r_[True,np.diff(b)>1e-9]]
def ray(cx,cy,c):
    """closed curve c seen along rays from (cx,cy)"""
    def f(t):
        e=np.exp(2j*np.pi*(t-.25)); ux,uy=e.real,e.imag; A=1/c.a**2; B=1/c.b**2; X,Y=cx-c.cx,cy-c.cy; a=A*ux**2+B*uy**2; b=A*X*ux+B*Y*uy; q=(A*X*X+B*Y*Y-1); r=-q/(b+np.sqrt(b*b-a*q)) if q<0 else 0
        return cx+1j*cy+r*e
    return f
def nested(radii,ecc=(),mu=None,K=None,kind=None,q=None):
    """circles, inner first, ecc = downward shift of each"""
    ecc=tuple(ecc)+(0.,)*(len(radii)-len(ecc)); cv=[sx.Ell(C0[0],C0[1]-e,r) for r,e in zip(radii,ecc)]; return sx.Scene(cv,kind,mu,K,q)
def truth(sc,load,ps=(6,8),nt=8,tmin=None):
    c=sc.cv[0]; cur=[lambda t:np.full_like(t,c.cx+1j*c.cy,dtype=complex)]+[ray(c.cx,c.cy,x) for x in sc.cv]       # t = 0 is the lowest point
    tb=tgrade(nt,(0.,1.),tmin) if tmin else tgrade(nt); sb=[np.array([0,.5,.8,.95,1.])]
    for k in range(1,len(sc.cv)): r=(sc.cv[k].a-sc.cv[k-1].a)/sc.cv[k-1].a; m=int(max(2 if not tmin else 4,np.ceil(np.log2(1+r)*2))); sb.append(np.linspace(0,1,m+1) if r<4 else ((1+r)**(np.arange(m+1)/m)-1)/r)
    out=[tr.solve(cur,sb,tb,sc.mu,sc.K,load,p) for p in ps]; r=out[-1]; r["terr"]=abs(out[0]["P"]/r["P"]-1); return r
def fB(x,y,k): return np.cos(3*x+1)*np.sin(4*y),np.sin(5*x-.3)*np.cos(2*y)+x,0*x
def pin(reg,a=3.):
    return lambda x,y,k:(0*x,0*x,(np.cos(a*x+y)+.3 if k==reg else 0*x))
def rot(reg): return lambda x,y,k:((-(y-C0[1]),(x-C0[0]),0*x) if k==reg else (0*x,0*x,0*x))
def push(reg): return lambda x,y,k:(0*x,(-1.+0*x if k==reg else 0*x),0*x)
def plate(a,b,mu,K):
    """thin ellipse of half axes a, b at the middle of the round room"""
    return sx.Scene([sx.Ell(*C0,a,b),sx.Ell(*C0,R0)],"sf",mu,K)
def platetruth(sc,load,ps=(7,9),nt=16,fine=None):
    e=sc.cv[0]; z=C0[0]+1j*C0[1]; f=np.sqrt(max(0,e.a**2-e.b**2)); el=lambda a,b:(lambda t:z+a*np.cos(2*np.pi*t)+1j*b*np.sin(2*np.pi*t)); cur=[el(f,0.),el(e.a,e.b),el(R0,R0)]
    g=R0-e.a; m=fine or max(1e-3,min(.03,.2*(e.b/e.a)))
    tb=tgrade(nt,(0.,.5,1.),m); r=R0/e.b; k=int(np.ceil(np.log2(r)))+1; sb=[np.array([0,1.]),np.r_[0,2.**-np.arange(k,-1,-1)]]
    out=[tr.solve(cur,sb,tb,sc.mu,sc.K,load,p) for p in ps]; r=out[-1]; r["terr"]=abs(out[0]["P"]/r["P"]-1); return r
