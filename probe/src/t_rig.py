"""first test: a rigid scene with the pair factor must give form B to roundoff"""
import os, sys, numpy as np; os.environ['UNI_PAIR']='1'
import mscene as ms, mform_r6uni as m, leanb as lb, time
for n in sys.argv[1:]:
    sc=ms.openset()[n]; t=time.time(); o=m.solve(sc,1.,(.37,.21)); t1=time.time()-t
    S=lb.Space([sc['room']]+[b['poly'] for b in sc['bodies']],[ms.cen(np.array(b['poly'])) for b in sc['bodies']],(.37,.21),1.); R=S.R()
    L=np.zeros((3,3)); X,W,_=lb.quad([np.array(sc['bodies'][0]['poly'])],np.array([.37,.21]),1.,.25,6); _,v=o.form.rig(X,1)
    for j,l in enumerate(sc['loads']): L[:,j]=np.einsum('dni,nd,n->i',v,np.array(l['f0'])+(X-l['c'])@np.array(l['A']).T,W)
    P=L.T@np.linalg.solve(R,L); print(n,abs(P/o.P-1)[np.eye(3)>0],o.info,S.n,S.npt,'%.1f s'%t1)
