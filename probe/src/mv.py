"""shrinking disc beside a wall with inertia (path of the shape given), and a step cut 10,000 times at a lattice line"""
import sys, json, time, numpy as np, sem
from lf import *; import sq; from xrun import film_lines
from fa import evalu
MI=1.
def oldf(so,yo):
    def uo(r,X):
        U=np.zeros((len(X),2)); m=np.zeros(len(X),int)
        for i,c in enumerate(so.cv): m[c.inside(X)]=i+1
        for q in set(m): k=m==q; U[k]=evalu(so,yo,q,X[k])[:2].T
        return U
    return uo
def step(cv,n,rdt,S,mu,pin,uo,opt,gap=None,ng=6,ngc=10):
    s,y,r,Q=lform(cv,n,opt,"disc",S,mu,rdt,pin,None,ng,ngc,xl=film_lines(cv,gap),yl=[cv[0].cen.imag],uold=uo); ac=ke=0.
    for q,P in Q.items():
        U=evalu(s,y,q,P[:,:2])[:2].T; ke+=(P[:,2]*(U**2).sum(1)).sum()
        if uo is not None: ac+=(P[:,2]*((U-uo(q,P[:,:2]))**2).sum(1)).sum()
    r["ke"]=float(ke)**.5; r["ac"]=float(ac)**.5; return s,y,r
def march(n,ns,opt,n1=None,g=.1):
    dt=.6/ns; A0=.17**2; B0=.12**2; uo=None; h=g/32; RHO=10.
    for k in range(n1 or ns):
        t0=time.time(); lost=.34*(k+1)/ns*A0; R1,R2=np.sqrt(A0-lost),np.sqrt(B0+lost); cv=[disc(.3,h+R1,R1),disc(.75,.17+h,R2)]; S=[0,1.,1.]; mu=[1.,MI,MI]; pin=[None,-10.5,0.]
        s,y,r=step(cv,n,RHO/dt,S,mu,pin,uo,opt,g); o=dict(k=k+1,acc=r["ac"]/dt,q=r["q"],P=r["P"],ke=r["ke"],res=r["res"],drop=r["drop"])
        if (k+1)%max(1,ns//4)==0:
            m=sem.Sem(sem.mesh(cv,split=.56-.0*k,film=h,tau0=.8),8); PT=m.solve(mu,S,RHO/dt,None,pin,uo); o["errq"]=r["q"]/m.flux[1]-1; o["errP"]=1-r["P"]/PT
        uo=oldf(s,y); print("STEP",n,ns,opt,json.dumps({a:float("%.6g"%b) for a,b in o.items()}),"%.0fs"%(time.time()-t0),flush=True)
def kick(n,opt):
    for nm,R0 in (("cross",.1125),("mid",.1125-.5/n*.6)):
        for e in (1e-2,1e-3,1e-4,1e-5,1e-6):
            d=e/n; v=.1; dt=d/v; mk=lambda R:[disc(.31,.2,R),disc(.75,.2,.09)]; S=[0,1e-6,1e-6]; pin=[None,-10.,0.]; mu=[1.,MI,MI]
            s,y,r=step(mk(R0+d/2),n,1e-9,S,mu,pin,None,opt); s1,y1,r1=step(mk(R0-d/2),n,10/dt,S,mu,pin,oldf(s,y),opt)
            print("KICK",n,opt,nm,"e %.0e speed %.3e change %.3e accel %.4e"%(e,r["ke"],r1["ac"],r1["ac"]/dt),"dropped",r["drop"],r1["drop"],"res %.0e %.0e"%(r["res"],r1["res"]),flush=True)
if __name__=="__main__":
    a=sys.argv
    if a[-1][0]=='v': MI=float(a.pop()[1:])
    if a[1]=='kick' and len(a)>4: sq.CUT=float(a[4])
    if a[1]=="march": march(int(a[2]),int(a[3]),a[4],int(a[5]) if len(a)>5 else None)
    else: kick(int(a[2]),a[3])
