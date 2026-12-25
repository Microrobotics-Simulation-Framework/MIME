import sys, json, time, numpy as np
from fa import *; import fa, sem
fB=lambda X,r: np.c_[np.sin(3*X[:,1])+X[:,0]**2, 2*np.cos(4*X[:,0]*X[:,1])*X[:,0]]
H=1/32.
isd=lambda cv: cv[0].disc is not None
def geomcase(nm,gap=None):
    if nm=="disc": return [disc(.45,.52,.2)]
    if nm=="rsq": return [rsq(.47,.52,.22,.3)]
    if nm=="bean": return [bean(.47,.51,.2,.5)]
    if nm=="ell": return [ell(.48,.52,.3,.1,.6)]
    g=gap*H
    if nm=="bb": return [disc(.3,.15+g,.15),disc(.7,.6,.12)]
    a={"dd":lambda:disc(.3,.17+g,.17),"rd":lambda:rsq(.3,0.,.17,.2),"bd":lambda:bean(.3,0.,.14,.5)}[nm]()
    if nm!="dd":
        yb=a.Z.imag.min(); t=a.T[np.argmin(a.Z.imag)]
        from scipy.optimize import minimize_scalar
        yb=minimize_scalar(lambda s:a.z(np.array([s])).imag[0],bounds=(t-.01,t+.01),method="bounded",options=dict(xatol=1e-13)).fun
        c=a.c.copy(); c[0]+=1j*(g-yb); a=Curve(a.k,c)
    return [a,disc(.75,a.cen.imag,.12)]
def film_lines(cv,gap):
    if gap is None: return []
    g=gap*H; i=np.argmin(cv[0].Z.imag); xf=cv[0].Z.real[i]; s=np.sqrt(2*.17*g)*.7; o=[xf]
    while s<H: o+=[xf-s,xf+s]; s*=2
    return o
def truth(cv,gap,S,mu,pin,f,p=10):
    m=sem.Sem(sem.mesh(cv,split=.53 if len(cv)==2 and abs(cv[1].cen.imag-.6)<1e-12 else .56,film=None if gap is None or gap>2 else gap*H,tau0=.8 if isd(cv) else .5),p); P=m.solve(mu,S,10.,f,pin); return P,m
def form(cv,gap,n,fm,lift,S,mu,pin,f,eig=False,ng=6,ngc=10,**k):
    s=Space(n,cv,[1]*len(cv),fm,lift,**k); Q=quad(n,cv,ng,ngc,xl=film_lines(cv,gap),yl=[cv[0].cen.imag] if s.q else [])
    A,b,dg,kp,off,bl=assemble(s,Q,mu,S,10.,f,pin)
    if not s.slope:
        for i in range(len(cv)): j=off[f"h{i}"]; kp[j:j+bl[f"h{i}"]]=False
    for i in range(len(cv)):
        if fm!="V": z=np.zeros(len(b)); z[off[f"p{i}"]:off[f"p{i}"]+s.N1]=1; z*=dg; z/=np.linalg.norm(z); z*=dg; A+=np.outer(z,z)
    y,r=solve(A,b,dg,kp,eig); r["P"]=float(b@y); r["N"]=int(kp.sum())
    if s.q: r["q"]=float(y[-1])
    for i in range(len(cv)): o=off[f"p{i}"]; v=y[o:o+s.N1]*dg[o:o+s.N1]; r[f"phi{i}"]=float(np.linalg.norm(v))
    if eig:
        e=r.pop("eig"); r["lo"]=float(e[0]); r["hi"]=float(e[-1])
        # surface numbers and q scaled as one block
        k_=np.nonzero(kp)[0]; ix=[j for nme in off if nme[0] in "ghq" for j in range(off[nme],off[nme]+bl[nme]) if kp[j]]
        pos=np.searchsorted(k_,ix); M=A[np.ix_(k_,k_)]/dg[k_][:,None]/dg[k_][None]
        if len(pos):
            w,Vv=np.linalg.eigh(M[np.ix_(pos,pos)]); L=Vv/np.sqrt(np.maximum(w,1e-300)); M[:,pos]=M[:,pos]@L; M[pos]=L.T@M[pos]; r["lob"]=float(np.linalg.eigvalsh(M)[0])
    return r,(s,y)
if __name__=="__main__":
    # args: case gap S muin form:lift[:opt] n-list
    a=sys.argv; nm=a[1]; gap=None if a[2]=="-" else float(a[2]); S0=float(a[3]); mi=float(a[4]); fms=a[5].split(","); ns=[int(x) for x in a[6].split(",")]
    cv=geomcase(nm,gap); two=len(cv)==2; S=[0]+[S0]*len(cv); mu=[1.,mi,1.][:len(cv)+1]; pin=[None,1.,None] if two else None; f=None if two else fB
    ps=(8,11) if gap is None or gap>1e-2 else (7,9)
    R=[truth(cv,gap,S,mu,pin,f,p)[0] for p in ps]; print("TRUTH",*a[1:5],repr(R[1]),"p8-p11 %.1e"%(R[0]/R[1]-1),flush=True)
    for fl in fms:
        q=fl.split(":"); o=q[2] if len(q)>2 else ""
        for n in ns:
            t=time.time(); fa.NQ=140 if o=="nq" else 60; r,_=form(cv,gap,n,q[0],q[1],S,mu,pin,f,eig=n<=32,slope=o!="noslope",bad=o=="bad",pflat={"flat":True,"E":"E"}.get(o,False),nokink=o in("nk","nkq"),mfac=1.5 if o=="m" else 1.,ng=9 if o in("qq","nkq") else 6,ngc=16 if o in("qq","nkq") else 10)
            print("ROW",*a[1:5],fl,n,"err %.3e"%(1-r["P"]/R[1]),"flow %.3e"%((1/r["P"]-1/R[1])/(1/R[1]-S0*(1/cv[0].area+1/cv[1].area))) if two else "",json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
