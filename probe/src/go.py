import sys,json
from own import *
def flow(s,kind,S):
    n=s.n; k=2*np.pi/n
    if kind=='none': return np.zeros(2*s.nn)
    if kind=='shear': return s.field(lambda x,y:(S/k*np.sin(k*y),0*x))
    if kind=='obl': return s.field(lambda x,y:(S/k/2*np.sin(k*(x+y)),-S/k/2*np.sin(k*(x+y))))
    if kind=='cell': return s.field(lambda x,y:(S/k*np.sin(k*x)*np.cos(k*y),-S/k*np.cos(k*x)*np.sin(k*y)))
    if kind in('pair','same'):
        def f(x,y):
            a=n/12; u=0*x; v=0*x
            for sg,cx in ((1,.36),(-1 if kind=='pair' else 1,.64)):
                for ox in(-1,0,1):
                    for oy in(-1,0,1):
                        X,Y=x-(cx+ox)*n,y-(.5+oy)*n; g=S*np.exp(-(X*X+Y*Y)/(2*a*a)); u=u-sg*Y*g; v=v+sg*X*g
            return u,v
        return s.field(f)
def V_(s,V): return np.r_[np.full(s.nn,float(V[0])),np.full(s.nn,float(V[1]))]
def jac(n,b,rule,V,kind,S,share=.1,eps=1e-5):
    s=Rig(n,b,rule,share); R=s.R.toarray(); M=s.MM.toarray(); R=np.vstack([R,V_(s,(1,0))@M,V_(s,(0,1))@M])   # shared speed itself left out
    Z=np.linalg.svd(R)[2][np.linalg.matrix_rank(R,1e-9):].T; L=np.linalg.cholesky(Z.T@M@Z); Z=np.linalg.solve(L,Z.T).T
    B=V_(s,V)+flow(s,kind,S); D=np.stack([s.step(B+eps*z)-s.step(B-eps*z) for z in Z.T],1)/(2*eps); J=Z.T@M@D
    return dict(gain=float(np.linalg.norm(J,2)**2),rho=float(np.abs(np.linalg.eigvals(J)).max()**2),pw10=float(np.linalg.norm(np.linalg.matrix_power(J,10),2)**.2))
def run(n,b,rule,V,kind,S,steps,noise=0.,share=.1,ref=None):
    s=Rig(n,b,rule,share); W=V_(s,V); u=flow(s,kind,S); u0=u.copy(); E0=s.E(u)
    if noise:
        x=s.sol(s.proj,s.MM@np.random.default_rng(3).standard_normal(2*s.nn)); x-=np.repeat(s.P(x)/s.vol.sum(),s.nn); u=u+x*np.sqrt(noise*(E0 or 1)/s.E(x))
    u=u+W; P0=s.P(u); e=[s.E(u-W)]; i={}; mis=dm=0; ds=[]; err=''
    for k in range(steps):
        try: u=s.step(u,i)
        except Exception as x: err=repr(x)[:80]; break
        e.append(s.E(u-W)); mis=max(mis,i['mis']); ds.append(i['d']); dm=max(dm,np.abs(s.P(u)-P0).max())
        if not e[-1]<1e6*e[0]: err='blow'; break
    e=np.array(e); g=e[1:]/e[:-1]-1
    return dict(maxgain=float(g.max()),nup=int((g>1e-9).sum()),E=float(e[-1]/e[0]),peak=float(e.max()/e[0]),dist=float(s.E(u-W-u0)/(E0 or 1)),mis=float(mis),d=float(max(ds)),mom=float(dm/s.vol.sum()),err=err,u=u-W)
if __name__=='__main__':
    out=open(sys.argv[1],'a')
    for a in sys.argv[2:]:
        k,a=a.split(':'); c=eval('dict(%s)'%a); r=(jac if k=='j' else run)(**c); r.pop('u',None); l=json.dumps(dict(k=k,c=c,**r)); print(l,flush=True); out.write(l+'\n')
