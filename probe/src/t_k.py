"""check of the kernels: slopes by differences, shares add to one"""
import numpy as np, unik as u
r=np.random.default_rng(0)
def f(x,both=True):
    o=np.zeros(6);q=np.zeros(6);u.panel(x[0],x[1],.1,.2,.45,.33,both,o,q);return o,q
for x in ([.3,.4],[.2,.2374],[.9,.9],[.5,.36],[.6,-.1],[.3,.2745],[.25,.2560]):
    x=np.array(x);e=1e-5*min(1,1); a=f(x); 
    for k in (0,1):
        gx=(f(x+[e,0])[k]-f(x-[e,0])[k])/(2*e);gy=(f(x+[0,e])[k]-f(x-[0,e])[k])/(2*e); s=np.r_[gx[0],gy[0],gx[1],gx[2],gy[2]]; print(x,k,'%.3g'%a[k][0],abs(s/a[k][1:]-1).max())
# far against near formula by splitting
for x in ([.3,.75],[.8,.6]):
    a=f(np.array(x)); g,w=np.polynomial.legendre.leggauss(60);g=(g+1)/2;w=w/2; L=np.hypot(.35,.13);p=np.array([.1,.2])+g[:,None]*[.35,.13]; R=np.hypot(*(np.array(x)-p).T)**-3; print(a[0][0]/(L*(w*R).sum())-1,a[1][0]/(L*(w*R*g*g*(3-2*g)).sum())-1)
