import numpy as np, sys, fade9
from fade9 import *
import scene9
m=scene9.march('glide-disc','FLAGSHIP')
for c in (1.,.5):
    F=Form(dict(R=.8),(8.,6.),2000.,c=c)
    for x in (3.65,3.7,3.77): M,K=F.mats(F.tables((x,3.05,0.))); fr=np.flatnonzero(alive(M,K)); print(c,x,'mass alone lo hi',ends(M,fr),'M/dt+K',ends((2000*M+K).tocsc(),fr),flush=True)
def none(M,K,S,x,on,dt): return x
def withK(M,K,S,x,on,dt): return x+solve((M+dt*K+dt/2*S).tocsc(),-dt*(S@x),on,sym=False)
for n,f in (('none',none),('withK',withK)):
    fade9.MODE=f; F=Form(dict(R=.8),(8.,6.),2000.,c=.5); L=march(F,m,.05,100.,.6); print(n,'\n Fx',np.round(L[4:,4],2),'\n Fy',np.round(L[4:,5],2),'\n hand-E %',np.round(100*(L[4:,10]-L[4:,12])/L[4:,9],2),flush=True)
