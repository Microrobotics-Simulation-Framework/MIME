"""is the solved flow continuous? walk lines through the scene; jump = change of speed over a step of 2e-5 not explained by its neighbours. python jumpcheck.py SCENE h"""
import sys,numpy as np,mscene as ms,mform_r6mt2 as f
sc=ms.openset()[sys.argv[1]]; h=float(sys.argv[2]); a=f.solve(sc,h); rng=np.random.default_rng(0); B=[np.array(b['poly']) for b in sc['bodies']]; room=np.array(sc['room']); out=[]
for _ in range(40):
    P=B[rng.integers(len(B))]; c=P[rng.integers(len(P))]+rng.normal(0,.25,2); t=rng.uniform(0,2*np.pi); s=np.linspace(-.6,.6,20001); X=c+s[:,None]*[np.cos(t),np.sin(t)]; X=X[ms.inpoly(X,room)]
    if len(X)<100: continue
    v=a.flow(X)[:-1]; sc_=np.sqrt((v**2).sum(2).mean(1))[:,None]+1e-300; d=np.sqrt((np.diff(v,axis=1)**2).sum(2))/sc_; med=np.maximum(np.roll(d,2,1),np.roll(d,-2,1)); J=(d-1.5*med)[:,3:-3]
    for k in np.argwhere(J>3e-3): out.append((round(float(J[k[0],k[1]]),4),int(k[0]),X[k[1]+3].round(5).tolist(),[bool(ms.inpoly(X[k[1]+3:k[1]+5],p).any()) for p in B],round(float(min(ms.segd(X[k[1]+3][None],p)[0] for p in B)),5)))
out.sort(key=lambda x:-x[0]); print(sys.argv[1:],len(out),'jumps (size, load, place, in body, distance to outline)'); [print(o) for o in out[:8]]
print('corners',[[p.round(3).tolist() for p in P[:: max(1,len(P)//6)]] for P in B])
