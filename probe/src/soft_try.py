import sys, soft, se, numpy as np, time
R=.8; g=float(sys.argv[1])
d=dict(bodies=[{'R':R}],room=[8,6],q0=[[4.03,R+g,0.]],mu=1.,move=dict(kind='free'),rho={}); A,_=se.one(d,100.,dict(N=6)); print('gap',g,'rigid',np.diag(A).round(3),A[0,2].round(4))
for a in [eval('dict(%s)'%x) for x in sys.argv[2:]]:
    t=time.time(); P,n=soft.solve(g,**a); print(a,n,np.diag(P).round(3),P[0,2].round(4),'sym %.0e left %.0e %.0fs'%(abs(P-P.T).max()/abs(P).max(),soft.solve.left,time.time()-t),flush=True)
