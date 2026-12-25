"""a soft disc pushed at the wall by a weight of its own: gap(cells of 1/32) stiffness inner-viscosity options lattices"""
import sys, json, time, numpy as np
from lf import *; from xrun import geomcase, film_lines, truth
a=sys.argv; gap=float(a[1]); S0=float(a[2]); mi=float(a[3]); cv=geomcase("dd",gap); S=[0,S0,S0]; mu=[1.,mi,mi]; f=lambda X,r: np.tile([0.,-1.],(len(X),1))*(r==1)
R=[truth(cv,gap,S,mu,None,f,p)[0] for p in (7,9)]; print("TRUTH",*a[1:4],repr(R[1]),"%.1e"%(R[0]/R[1]-1),flush=True)
for o in a[4].split(","):
    for n in [int(x) for x in a[5].split(",")]:
        t=time.time(); s,y,r,_=lform(cv,n,o,"disc",S,mu,10.,None,f,9,16,eig=n<=16,xl=film_lines(cv,gap),yl=[cv[0].cen.imag]); print("SQZ",*a[1:4],o,n,"err %.3e"%(1-r["P"]/R[1]),"resist x %.3f"%(R[1]/r["P"]),json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
