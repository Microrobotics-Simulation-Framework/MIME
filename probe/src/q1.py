"""the open side of Q1: how good is the pressure added up at points, and is it the only difference to the old program (linear stuff)"""
import sys; sys.path[:0]=['.','oldp']
import numpy as np, mscene as ms, oldscene, core, math
sc=ms.openset()['Q1_slot_p3']; sc['fluid']['n']=1.
a=oldscene.solve(sc).a; s=a.sp; f=a.F[:,0]; b=s.F['v']; g=np.zeros(s.N)
print({k:c for k,c in s.col.items() if k[1]=='w'}, [f[c] for k,c in s.col.items() if k[1]=='w'], 'others', abs(f).max(), np.sort(abs(f))[-6:])
i=np.argsort(-abs(f))[:6]; nm=[k for k,w in zip(s.col,s.wide.values()) for _ in range(w)]; print([nm[j] for j in i])
import mform_order as mf; o=mf.solve(sc); print(a.F[:,0]@a.Z[:,0]/o.P[0,0]-1)
F=np.zeros((s.N,1)); F[s.F['v'].col(('w',1)),0]=10.; s.now=s.K; z=s.factor(s.K)(F,np.zeros(s.N),np.zeros(1))[:,0]; print('exact end force', F[:,0]@z/o.P[0,0]-1)
