import sys,numpy as np,mscene as ms,mform_r6mt3 as F
sc=ms.openset()[sys.argv[1]]; f=F.Form(sc,1.,(.37,.21)); X,W,R=f.points(); d=np.zeros(9000); big=[]
for r in range(f.nb+1):
    if f.rigid[r]: continue
    j=np.flatnonzero(R==r)
    for p,ix,v,g in f.cells(X[j],r):
        z=(g**2).sum(0)*W[j[p]][:,None]; d[ix]+=z.sum(0); k=np.unravel_index(z.argmax(),z.shape); big.append((z.max(),r,X[j[p[k[0]]]].round(6).tolist(),int(ix[k[1]]),W[j[p[k[0]]]]))
lab={v:k for k,v in f.lat.items()}
def nm(i):
    for a,b,l in f.lab:
        if a<=i<b: return l
    return max((v,k) for v,k in lab.items() if v<=i)[1]
o=np.argsort(-d)[:12]; print([(int(i),nm(i),float('%.3g'%d[i])) for i in o]); big.sort(reverse=True)
for b in big[:8]: print(b,nm(b[3]))
G=f.G; print(np.array(sc['room']),[ (q.reg,q.P.round(3).tolist() if len(q.P)<4 else len(q.P)) for q in G.pieces])
