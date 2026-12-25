import numpy as np
from geom import *; from jets import *
r=np.random.default_rng(0); P=r.uniform(-3,3,(6,2)); S=np.array([[-1,.2,1.3,-.4],[0,1,.5,2.]])
P[0]=[2.6,-.74]
f=seg_pot(P,S); e=1e-4
def F(P): return seg_pot(P,S)[0]
ex=np.array([e,0]);ey=np.array([0,e])
print(abs(f[1]-(F(P+ex)-F(P-ex))/2/e).max(),abs(f[2]-(F(P+ey)-F(P-ey))/2/e).max())
g=lambda P:seg_pot(P,S)
D=(g(P+ex)-g(P-ex))/2/e; E=(g(P+ey)-g(P-ey))/2/e
print(abs(dx(f)-D[:6]).max(),abs(dy(f)-E[:6]).max())
t=np.linspace(0,1,200001); q=S[0,:2]+t[:,None]*(S[0,2:]-S[0,:2]); L=np.hypot(*(S[0,2:]-S[0,:2]))
print([np.trapezoid(1/((p-q)**2).sum(1),t)*L/np.pi-seg_pot(p[None],S[:1])[0,0] for p in P])

from jets import seg_pot3
S=np.array([[-1,.2,1.3,-.4]]); f=seg_pot3(P,S); G=lambda P:seg_pot3(P,S); D=(G(P+ex)-G(P-ex))/2/e; E=(G(P+ey)-G(P-ey))/2/e
print('p3',abs(dx(f)-D[:6]).max(),abs(dy(f)-E[:6]).max()); print([np.sqrt(np.trapezoid(1/((p-q)**2).sum(1)**1.5,t)*L/2)-f[0,i] for i,p in enumerate(P)])
from scenes import make
for n,g in (('disc',.001),('spin_0.01',0),('three',.001),('comb_0.1',.01)):
    for a in (0,.4):
        s=make(n,g)[0].placed(a,(.1,.2)); Q=Quad(s,1.); A=0; m=0
        for c in Q.cells(): p,w=Q.cell(*c);A+=w.sum();m+=len(w)
        print(n,a,54-A,m)
