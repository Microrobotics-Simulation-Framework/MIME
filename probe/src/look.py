import tsc, sys, time
from disc import Disc
for f,n in (('ord',24),('chan',16),('film',16),('join',16),('sliv',20)):
    for i in range(n):
        g,P,w,o=tsc.scene('%s:%d'%(f,i)); print('%s:%d'%(f,i),w,[list(map(int,a))+[int(b)] for a,b in zip(g.o[1:],g.n[1:])])
