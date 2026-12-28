"""a few steps of a march beside the reference: python mlook.py NAME h steps [every]"""
import sys,time,importlib,os,numpy as np,mscene as ms,mref,mform_r6mt3 as F
q=ms.marches()[sys.argv[1]][:int(sys.argv[3])]; h=float(sys.argv[2]); a=b=None
for i,sc in enumerate(q):
    t=time.time(); a=F.solve(sc,h=h,old=a); t=time.time()-t; b=mref.solve(sc,.7,b); print(i,'W %.4f %.4f'%(a.W,b.W),'F',np.round(a.F,3).tolist(),np.round(np.asarray(b.F),3).tolist(),'%.1fs'%t,a.info['unknowns'],a.info['dropped'],flush=True)
