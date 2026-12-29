from con import *
import mine
o=dict(marks='.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6',pose='',gd='100'); t='disc:1e-6:100'; r=build(t,1.,o); L=lds(r)
J=truth(r,L,.8,4); print('judge',np.diag(J.P)); r.sc.gd=1.; J=truth(r,L,.8,4); print('judge gd1',np.diag(J.P))
R=mine.Ref(msh(r,.9,2),[100.],L,3); T=np.eye(len(L))[:,:r.ns]; T=np.c_[T,np.stack([np.isin(np.arange(len(L)),np.arange(a,a+n)).astype(float) for a,n in r.multi],1)]; print('mine',np.diag(T.T@R.P@T),R.bad)
x,w,lab=mpts(msh(r,1.4,1),4); u=solve(r,x,w,lab,L,chol=False); print('form',np.diag(u.P),u.n)
