"""events along a path through one cell: jump of the steady force and kick in motion at three step sizes. python hev.py FORM 1/h gap [direction]"""
import sys, json, time, numpy as np
from hb import *
def keyat(m,x,g):
    S=Sp.__new__(Sp); h=1/m; i,j=np.meshgrid(np.arange(LX*m),np.arange(LY*m),indexing="ij"); x0,y0=i*h,j*h; c=(x,R0+g); nr=np.hypot(np.clip(c[0],x0,x0+h)-c[0],np.clip(c[1],y0,y0+h)-c[1]); fr=np.hypot(np.maximum(abs(x0-c[0]),abs(x0+h-c[0])),np.maximum(abs(y0-c[1]),abs(y0+h-c[1]))); return ((nr<R0)&(fr>R0)).tobytes()
def events(key,a,b,N=400):
    xs=np.linspace(a,b,N+1); ks=[key(x) for x in xs]; ev=[]
    for p,q,k,l in zip(xs,xs[1:],ks,ks[1:]):
        if k==l: continue
        lo,hi=p,q
        while hi-lo>1e-10:
            z=(lo+hi)/2
            if key(z)==k: lo=z
            else: hi=z
        ev.append((lo+hi)/2)
    return ev
if __name__=="__main__":
    a=sys.argv; form=a[1]; m=int(a[2]); g=float(a[3]); lim=int(a[4]) if len(a)>4 else 999; x0=4.0137; ev=events(lambda x:keyat(m,x,g),x0,x0+1/m); q=np.diff(ev); mid=ev[int(np.argmax(q))]+q.max()/2 if len(ev)>1 else x0+.5/m
    print("EVENTS",form,m,g,len(ev),[round(e,5) for e in ev],flush=True)
    for nm,e in [("event",e) for e in ev[:lim]]+[("quiet",mid)]:
        r=[]; 
        for d in (1e-6,):
            S=[Sp(form,m,(e+s*d,R0+g)).build() for s in (-1,1)]; F=[[s.solve(U)[1][i]*(1 if i==0 else -1) for U,i in (((1.,0),0),((0,-1.),1))] for s in S]; print("STEADY",form,m,g,nm,"%.6f"%e,"jump along %.2e approach %.2e"%(F[1][0]/F[0][0]-1,F[1][1]/F[0][1]-1),flush=True)
        for d in (1e-2/m,1e-3/m,1e-4/m):
            F0,o=path(form,m,(e-1.5*d,R0+g),(1.,0.),d,3,10.); f=[p[0][0] for p in o]; print("KICK",form,m,g,nm,"%.6f"%e,"step %.0e F0 %.4e kick %.3e"%(d*m,F0[0],(f[1]-(f[0]+f[2])/2)/F0[0]),"velocity change %.3e %.3e %.3e"%tuple(p[1] for p in o),flush=True)
