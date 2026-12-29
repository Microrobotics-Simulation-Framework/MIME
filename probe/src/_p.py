import sys; sys.argv=['x','y']
from mform import *
c=cases.get('fr_325982986_3'); sh=Shape(c.P); kw=dict(hb=.25,loc=.5,rf=5.,fine=4,marks=0,rho=c.drho/.02,seg=.05)
b=Foot(sh,c.mp,1.,**kw); sc=FScene([b],h=.5,rho=c.rho/.02,off=c.off); print(b.P.min(0),b.P.max(0),[len(p[0]) for p in b.parts])
rng=np.random.default_rng(0); x=rng.uniform([2.3,1.6],[6.,4.8],(24000,2)); x=x[~Shape(b.P).inside(x[:,0],x[:,1])]; x=np.r_[x, np.c_[rng.uniform(5.74,5.79,3000),rng.uniform(3.05,3.35,3000)]]
M=[]
for q in np.array_split(np.arange(len(x)),12):
    g=sc.rows(np.ascontiguousarray(x[q]),np.zeros(len(q),int)); M.append(np.c_[abs(g[0]).max(1).toarray().ravel(),abs(g[3]).max(1).toarray().ravel(),g[0].argmax(1).ravel().T if 0 else np.zeros(len(q))])
M=np.concatenate(M); d=dist.avg(np.ascontiguousarray(x),b.seg,np.zeros((len(b.seg),0,4)))[0][:,0]
j=np.argsort(-M[:,0])[:12]
for k in j: print(x[k].round(5),'d %.4f'%d[k],M[k])
print('typical',np.median(M,0),np.quantile(M,.999,0)); print('offsets',sc.oF,sc.oZ,sc.oS,sc.oQ,sc.oX,sc.N)
