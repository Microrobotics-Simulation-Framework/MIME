"""coatfold.py SCENE POINT T: coat triangles at the inner times: least area against the laid one, straight way + bow (the build) and least distortion there. Diagnosis"""
import sys,time; sys.path.insert(0,'.'); import numpy as np, step as st, form as fo, scene as sc, matter as mt
s=sc.Scene('soft_scenes.json',sys.argv[1],sys.argv[2]); F=fo.Form(s.room,s.bodies,s.rho,s.mu,.025,float(sys.argv[4]),s.mass); m=st.March(F,s); M=m.m[1]; g=M.g; T=g.T[g.tag==0]; A0=mt.areas(g.X[T]); b0=m.bent; log=[]
def bent(P1,z,dt=1.,bow=None):
    o=b0(P1,z,dt,bow); P=o[1][0]; r=(mt.areas(P[T])/A0); log.append((z,r.min(),g.X[T[r.argmin()]].mean(0).round(4).tolist()))
    return o
m.bent=bent
while m.t<float(sys.argv[3])-1e-9:
    log.clear(); e=''; w=time.time()
    try: h=m.advance(.05)
    except fo.Stop as x: e=str(x)
    r=(mt.areas(m.P[1][T])/A0).min(); k=min(log,key=lambda x:x[1]); print('t %.3f end coat %.3f inner %.3f at z %.2f, %s  matter %.3f %s %.0f s'%(m.t,r,k[1],k[0],k[2],M.det(m.X[1]),e,time.time()-w),flush=True)
    if e: break
