import numpy as np, model as m, sys, time
def pair(g, R=(.8,.8), a=.7, mid=(4.,3.)):
    d=R[0]+R[1]+g; u=np.array([np.cos(a),np.sin(a)]); mid=np.array(mid); w=R[1]**2/(R[0]**2+R[1]**2)
    return np.array([mid+u*d*w, mid-u*d*(1-w)])
def scene(name, rho):
    push=None; F=rho*.8            # push: a few times the drag at speed 1
    if name=='head': P=pair(.3,a=0.); v=[[-1,0],[1,0]]; R=[.8,.8]
    elif name=='wall': P=np.array([[4.,.95]]); v=[[.7,0.]]; R=[.8]; push=[[0,-F,0]]
    elif name=='roll': P=np.array([[2.,.81]]); v=[[1.,0.]]; R=[.8]; push=[[F/4,-F/4,0]]
    elif name=='obl': P=np.array([[2.6,2.7],[4.8,3.3]]); v=[[1,0],[-1,0]]; R=[.8,.5]
    elif name=='obl2': P=np.array([[2.6,2.4],[4.8,3.5]]); v=[[1,0],[-1,0]]; R=[.8,.8]
    elif name=='graze': P=np.array([[2.4,2.2],[4.8,3.79]]); v=[[1,0],[-1,0]]; R=[.8,.8]
    elif name=='row': P=np.array([[1.5,3.],[3.3,3.],[5.0,3.05]]); v=[[1.5,0],[0,0],[0,0]]; R=[.8,.8,.7]
    elif name=='corner': P=np.array([[1.2,1.1]]); v=[[-.7,-.5]]; R=[.8]; push=[[-F,-F,0]]
    elif name=='corner2': P=np.array([[.9,.95],[2.3,1.9]]); v=[[0,0],[-1.,-.6]]; R=[.8,.8]; push=[[0,0,0],[-F,-F/2,0]]
    elif name.startswith('turn'):   # turn1e-3: a pair turning as one body, relative speed 1
        g=float(name[4:]); P=pair(g); R=[.8,.8]; w=1/(1.6+g); r=P-P.mean(0); s=m.Sys(R,rho)
        x=np.zeros((2,4)); x[:,1]=-w*r[:,1]; x[:,2]=w*r[:,0]; x[:,3]=w; return s,P,m.quiet(s,P,x)
    s=m.Sys(R,rho,push=push); x=m.start(P,np.array(v,float)); return s,P,m.quiet(s,P,x)
def over(g, rho, press):
    """disc 0 held (very heavy, at rest); disc 1 lies on it at 40 degrees from the top and is pushed down: it slides round and off"""
    P=np.array([[4.,2.5],[4+(1.6+g)*np.sin(.7),2.5+(1.6+g)*np.cos(.7)]]); s=m.Sys([.8,.8],rho,push=[[0,0,0],[0,-press*rho*.8,0]])
    s.M[1:4]=1e13; return s,P,np.zeros(8)
_sc=scene
def scene(name,rho):
    if name.startswith('over'): g,p=name[4:].split('_'); return over(float(g),rho,float(p))
    return _sc(name,rho)
