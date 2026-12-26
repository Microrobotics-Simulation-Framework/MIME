"""control: slopes of the given flow against differences: python slopes.py [key=val]"""
import sys, numpy as np, vform, scenes, iface
for z in sys.argv[1:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
for sc in (iface.scene('a','t',scenes.ROOM,[iface.box((4.3,.8),2.4,.05,.1)]), iface.scene('a','t',scenes.ROOM,[iface.box((2.6,1.2),2.4,1.6),iface.box((5.5,1.3),2.4,1.6,.1)])):
    n=len(sc['paths']); po=vform.Pose(sc,np.zeros((n,3)),1.,scenes.OFF); po.solve(np.eye(3*n)); s=po.sp[0]; r=np.random.default_rng(0).integers(len(s.X),size=400); X=s.X[r]; X=X[np.nan_to_num(s.b.dist(X)[:,:,0]).min(0)>.02]; m,V,G=s.glob(X); e=1e-6
    for k in (0,1):
        d=np.eye(2)[k]*e; a,b=s.glob(X+d),s.glob(X-d); print('velocity',abs((a[1]-b[1])/2/e-G[...,k]).max()/abs(G).max(),'lattice factor',abs((a[0][0]-b[0][0])/2/e-m[1+k]).max())
