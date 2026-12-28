"""where a squeezed sheet's volume change is wrong: along and across. python dq.py FORM SCENE"""
import sys, importlib, numpy as np, mscene as ms, mref
sc=ms.openset()[sys.argv[2]]; f=importlib.import_module(sys.argv[1]); o=f.solve(sc); r=mref.Ref(sc,.4); P=np.array(sc['bodies'][0]['poly']); X,e=ms.within(P); a,b=ms.divergence(o.flow,P),ms.divergence(r.flow,P); t=(P[1]-P[0]); L=np.hypot(*t); t/=L; n=np.array([-t[1],t[0]]); s=(X-P[0])@t; y=(X-P[0])@n; T=(P[3]-P[0])@n; q=np.round(y/T,3)
print('swell load, col 5: rows across, columns along; form / truth')
sb=np.floor(s/L*12).astype(int)
for c in (5,3):
    for u in np.unique(q): print('%.2f'%u,' '.join('%6.3f/%6.3f'%(a[c][(q==u)&(sb==k)].mean(),b[c][(q==u)&(sb==k)].mean()) for k in range(12)))
