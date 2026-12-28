from mine import *
P=np.array([[3.4,.5],[5,.5],[5,1.7],[3.4,1.7]]); M=mesh([P],[],[],(8.,6.),2.); L=[(0,lambda x: np.c_[0*x[:,0],0*x[:,0]+1/1.92])]
import mine
for mine.DEL in (1e-4,1e-6,1e-8):
  print(mine.DEL)
  for mu in (1.,1e3,1e6):
     for k in (2,3): r=Ref(M,[mu],L,k); print(mu,k,r.nt,r.P,r.bad,r.dv,r.it,r.last)
