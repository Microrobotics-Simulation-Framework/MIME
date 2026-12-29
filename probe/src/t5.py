from con import *
import mine
def con(M):                                        # facing-face check: nodes of the film side that no body triangle holds
    p,e,lab=M; f=np.unique(e[lab==0]); b=np.unique(e[lab==1]); s=np.sort(np.concatenate([e[:,[0,1]],e[:,[1,2]],e[:,[2,0]]]),1); u,c=np.unique(s,axis=0,return_counts=True); one=u[c==1]; y=p[one].mean(1); inn=(y[:,0]>1e-9)&(y[:,0]<8-1e-9)&(y[:,1]>1e-9)&(y[:,1]<6-1e-9); z=p[one[inn]]; return inn.sum(), y[inn][:6], np.hypot(*(z[:,0]-z[:,1]).T)[:6]
for t in ('disc:1e-6:100','disc:1e-4:1e6','discb:1e-5:100:1e4','discs:1e-4:100:1e4','post:.0005:1.46e4','ring:.03:100','pads:1e-6:100'):
    r=build(t,1.,dict(gd='100')); 
    for q in (1.4,.8): print(t,q,con(msh(r,q,3)))
