"""one case: name gap(cells of 1/32) stiffness inner-viscosity options(opt:weight[:points]) lattices"""
import sys, json, time, numpy as np, fa
from lf import *; from xrun import geomcase, film_lines, truth, fB
a=sys.argv; nm=a[1]; gap=None if a[2]=="-" else float(a[2]); S0=float(a[3]); mi=float(a[4]); cv=geomcase(nm,gap); two=len(cv)==2; S=[0]+[S0]*len(cv); mu=[1.,mi,1.][:len(cv)+1]; pin=[None,1.,None] if two else None; f=None if two else fB
R=[truth(cv,gap,S,mu,pin,f,p)[0] for p in ((8,11) if gap is None or gap>1e-2 else (7,9))]; print("TRUTH",*a[1:5],repr(R[1]),"%.1e"%(R[0]/R[1]-1),flush=True); st=S0*(1/cv[0].area+1/cv[1].area) if two else 0
for o in a[5].split(","):
    q=o.split(":"); ng,ngc=(14,24) if q[-1]=="Q" else (9,16) if len(q)>2 else (6,10)
    for n in [int(x) for x in a[6].split(",")]:
        t=time.time(); fa.NQ=60; s,y,r,_=lform(cv,n,q[0],q[1],S,mu,10.,pin,f,ng,ngc,eig=n<=24,xl=film_lines(cv,gap),yl=[cv[0].cen.imag] if two else [])
        print("ROW",*a[1:5],o,n,"err %.3e"%(1-r["P"]/R[1]),"flow %.3e"%((1/r["P"]-1/R[1])/(1/R[1]-st)) if two else "",json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
