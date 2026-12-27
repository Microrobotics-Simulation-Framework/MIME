"""are the shares smooth? walk random straight lines in a region; a jump = change of slope over a step not explained by the curvature. python smoothcheck.py SCENE .."""
import sys,numpy as np,mscene as ms
from geom import *
def per(G,r,X):
    O,H0,fr=G.reg[r].shares(X); T={}
    for o in O: z=T.setdefault(o['e'],np.zeros((6,len(X)))); z[:,o['i']]+=o['H']
    T['open']=H0; return T
if __name__=='__main__':
    O=ms.openset(); rng=np.random.default_rng(1)
    for n in sys.argv[1:]:
        sc=O[n]; G=Geo(sc,2.); lo,hi=G.room.min(0),G.room.max(0); out=[]
        for _ in range(60):
            b=G.B[rng.integers(len(G.B))] if G.B else G.room; a=b[rng.integers(len(b))]+rng.normal(0,.5,2); t=rng.uniform(0,2*np.pi); d=np.array([np.cos(t),np.sin(t)]); s=np.linspace(0,1.,8001); st=s[1]; X=a+s[:,None]*d; R=np.where(inpoly(X,G.room),G.where(X),-1)
            for r in range(G.nb+1):
                j=np.flatnonzero(R==r)
                if len(j)<10: continue
                T=per(G,r,X[j]); q=np.flatnonzero(np.diff(j)==1)
                for e,h in T.items():
                    g=h[1]*d[0]+h[2]*d[1]; c=h[3]*d[0]**2+2*h[4]*d[0]*d[1]+h[5]*d[1]**2
                    for nm,f,f1 in (('value',h[0],g),('slope',g,c)):
                        J=abs(f[q+1]-f[q]-st*(f1[q]+f1[q+1])/2); lim=st*(abs(f1[q])+abs(f1[q+1])+1)*.5+1e-9; k=np.flatnonzero((J>.02)&(J>lim))
                        for i in k: out.append((round(float(J[i]),3),nm,'reg',r,'piece',e,(X[j[q[i]]]-0).round(4).tolist()))
        out.sort(key=lambda x:-x[0]); print(n,len(out),'jumps'); [print('  ',o) for o in out[:7]]
        for i,p in enumerate(G.pieces): print('     piece',i,p.reg,p.P[0].round(2),p.P[-1].round(2)) if out else 0
