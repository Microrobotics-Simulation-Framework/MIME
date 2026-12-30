"""the six motions' potentials give exactly those speeds (control of signs), strain nought"""
import numpy as np, form3 as f
y=np.random.default_rng(0).normal(size=(5,3)); F=np.zeros((10,5)); F[0]=1; A=np.zeros((6,40)); f.motions(A,0,y,F,np.ones(5),np.ones(5)); U=A[:,25:].reshape(6,3,5).transpose(0,2,1); e=np.eye(3)
print('strain',abs(A[:,:25]).max(),'speed off',max(max(abs(U[m]-e[m]).max(),abs(U[3+m]-np.cross(e[m],y)).max()) for m in range(3)))
