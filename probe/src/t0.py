import sys, time, numpy as np, multi as m
from multi import *
H=float(sys.argv[1]); L=(4,5.5); g=float(sys.argv[2]); a=float(sys.argv[3]); lay=float(sys.argv[4]) if len(sys.argv)>4 else 3*H
k=eval(sys.argv[5]) if len(sys.argv)>5 else {}
lev=H/.25; rb=float(k.pop('rb',.05)); m.HDEG=k.pop('deg',3); m.KF=k.pop('KF',11); h0=k.pop('h0',.015); gg=k.pop('g',.4)
A=Disc(1.,lay,2*H if lay>2*H else lay,H,lev=lev,h0=h0,g=gg); B=Disc(rb,lay,2*H if lay>2*H else lay,H,lev=lev,h0=min(h0,.3*rb),g=gg)
s=Many(L,H,[A,B],**k); t=time.time()
C=np.array([[2.,1.75,0],[2.,1.75+1+g+rb,0]]); J=held(s,C,a); np.set_printoptions(precision=6,linewidth=160)
print('H',H,'gap',g,'a',a,'n',s.nun,'pts',s.npt,'sec %.1f'%(time.time()-t)); print(np.diag(J), 'sym',abs(J-J.T).max()/abs(J).max())
