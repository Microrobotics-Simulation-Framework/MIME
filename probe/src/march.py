"""A gas body loses volume beside a wall, a second one gains it; inertia, stored pressures, moving surfaces. Also a small-step test at a lattice line."""
import sys, time, json, numpy as np
from fa import *; import fa, sem
RHO=10.; KB=10.
def lines(cv,n):
    o=[]
    for c in cv[:1]:
        i=np.argmin(c.Z.imag); g=c.Z.imag[i]; x=c.Z.real[i]; s=np.sqrt(.34*g)*.7; o+=[x]
        while s<1/n: o+=[x-s,x+s]; s*=2
    return o
def step(cv,n,rdt,S,mu,pin,old,thr=0.,lift="gen",opt=True,form="A"):
    s=Space(n,cv,[1]*len(cv),form,lift,nokink=opt); Q=quad(n,cv,6,10,xl=lines(cv,n)); uo=None
    if old is not None:
        so,yo=old
        def uo(r,X):
            U=np.zeros((len(X),2)); m=np.zeros(len(X),int)
            for i,c in enumerate(so.cv): m[c.inside(X)]=i+1
            for q in set(m): k=m==q; U[k]=evalu(so,yo,q,X[k])[:2].T
            return U
    A,b,dg,kp,off,bl=assemble(s,Q,mu,S,rdt,None,pin,uo)
    if thr:
        for nme in off:
            if bl[nme]==s.N1: j=slice(off[nme],off[nme]+s.N1); kp[j]&=dg[j]>thr*dg[j].max()
    for i in range(len(cv)): z=np.zeros(len(b)); z[off[f"p{i}"]:off[f"p{i}"]+s.N1]=1; z*=dg; z/=np.linalg.norm(z); z*=dg; A+=np.outer(z,z)
    y,r=solve(A,b,dg,kp); ke=ac=0.
    for q,P in Q.items():
        U=evalu(s,y,q,P[:,:2])[:2].T; ke+=(P[:,2]*(U**2).sum(1)).sum()
        if uo is not None: ac+=(P[:,2]*((U-uo(q,P[:,:2]))**2).sum(1)).sum()
    return s,y,dict(P=float(b@y),q=float(y[-1]),ke=float(ke),ac=float(np.sqrt(ac)),res=r["res"],chol=r["chol"]),uo
def surfvel(s,y,i,N=256):
    t=np.arange(N)*2*np.pi/N; c=s.cv[i]; off={}; o=0
    for nme,k in s.names(): off[nme]=o; o+=k
    M=s.M[i]; g=y[off[f"g{i}"]:][:2*M+1]; h=y[off[f"h{i}"]:][:2*M+1]; d=c.z(t,1); G=(modes(t,M,1)@g)*d/abs(d)**2+(modes(t,M)@h)*(-1j*d/abs(d))
    z=c.z(t); p=s.pair(np.c_[z.real,z.imag]); G=G+y[-1]*(p.a[1]+1j*p.a[2]); return -1j*G
def move(c,v,dt,K=14):
    N=len(v); t=np.arange(N)*2*np.pi/N; F=np.fft.fft(c.z(t)+dt*v)/N; k=np.fft.fftfreq(N,1/N).round().astype(int); m=abs(k)<=K; return Curve(k[m],F[m])
def march(n,ns,T=.6,snaps=4):
    dt=T/ns; cv=[disc(.3,.17+.1/32,.17),disc(.75,.17+.1/32,.12)]; A0=[c.area for c in cv]; p=[-10.5,0.]; old=None; st=0.
    for k in range(ns):
        t0=time.time(); S=[0,KB*dt,KB*dt]; mu=[1.,1.,1.]; pin=[None,p[0],p[1]]
        s,y,r,uo=step(cv,n,RHO/dt,S,mu,pin,old); fl=r["q"]
        out=dict(k=k+1,t=(k+1)*dt,**{a:float("%.6g"%b) for a,b in r.items()},p1=p[0],p2=p[1],vol=cv[0].area/A0[0],vol2=cv[1].area/A0[1],gap=float(cv[0].Z.imag.min()),top=float(cv[0].Z.imag.max())); out["acc"]=r["ac"]/dt
        if (k+1)%max(1,ns//snaps)==0:
            
            m=None
            for sp_ in (.56,.54,.52):
                for t0_ in (.8,.6,.45,.3):
                    if m is None:
                        try: m=sem.Sem(sem.mesh(cv,split=sp_,film=out["gap"],tau0=t0_),7)
                        except AssertionError: pass
            assert m is not None
            PT=m.solve(mu,S,RHO/dt,None,pin,uo); out["truth_q"]=m.flux[1]; out["errP"]=1-r["P"]/PT; out["errq"]=fl/m.flux[1]-1
            g=np.unique(m.gl[m.reg==0]); X=m.xg[g]; dd=[abs(X[:,0]+1j*X[:,1]-c.z(c.near(X))) for c in cv]; ok=(dd[0]>1e-3)&(dd[1]>1e-3); g=g[ok][::max(1,ok.sum()//200)]
            U=evalu(s,y,0,m.xg[g]); uT=m.u[g]+1j*m.u[g+m.nv]; e=abs(U[0]+1j*U[1]-uT); out["errv"]=float(np.sqrt((e**2).mean()/(abs(uT)**2).mean())); out["errvmax"]=float(e.max()/abs(uT).max())
        cv=[move(cv[0],surfvel(s,y,0),dt),move(cv[1],surfvel(s,y,1),dt)]
        en=.5*RHO*r["ke"]; p=[p[0]-KB*dt*fl/cv[0].area,p[1]+KB*dt*fl/cv[1].area]; out["energy"]=en+sum(q*q*c.area/(2*KB) for q,c in zip(p,cv))
        old=(s,y); print("STEP",n,ns,json.dumps(out),"%.0fs"%(time.time()-t0),flush=True)
def kick(n,thr,opt=True,places=None):
    """a steady field, then the radius shrinks by e; top of the disc a hair over a lattice line before, under after (cross) or in mid-cell (mid)"""
    for nm,R0 in places or (("cross",.1125),("mid",.1125-.5/n*.6)):
        for e in (1e-2,1e-3,1e-4,1e-5,1e-6):
            d=e/n; v=.1; dt=d/v; mk=lambda R:[disc(.31,.2,R),disc(.75,.2,.09)]; S=[0,1e-6,1e-6]; pin=[None,-10.,0.]; mu=[1.]*3
            lf="disc"; s,y,r,_=step(mk(R0+d/2),n,1e-9,S,mu,pin,None,thr,lf,opt); 
            s1,y1,r1,_=step(mk(R0-d/2),n,RHO/dt,S,mu,pin,(s,y),thr,lf,opt); s2,y2,r2,_=step(mk(R0-d/2),n,RHO/dt,S,mu,pin,(s1,y1),thr,lf,opt)
            print("KICK",n,thr,nm,"e %.0e dt %.1e"%(e,dt),"speed %.3e change %.3e accel %.4e"%(np.sqrt(r["ke"]),r1["ac"],r1["ac"]/dt),"next, no motion %.4e"%(r2["ac"]/dt),"dq/q %.2e"%(r1["q"]/r["q"]-1),flush=True)
if __name__=="__main__":
    a=sys.argv
    if a[1]=="march":
        if len(a)>4: M=lambda R:max(2,int(2*np.pi*R*int(a[2])/4)); fa.MFIX=[M(.17),M(.12)]
        march(int(a[2]),int(a[3]))
    elif a[1]=="count":     # radius passing the size where the page's rule drops one surface mode
        n=int(a[2]); R=1/(2*np.pi)
        if len(a)>3: fa.MFIX=[int(n/4),max(2,int(2*np.pi*.09*n/4))]
        kick(n,0.,True,(("mode" if len(a)==3 else "fixed",R),))
    else: kick(int(a[2]),float(a[3]),len(a)<5)
