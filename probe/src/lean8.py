"""lean8.py SCENES CELLS: yardstick: the frozen rigid form of round 7 (lean_yardstick.py = r7crr/frozen/leanb.py, unchanged) on the dense scenes, old flow from the same file"""
import sys, os, time, numpy as np


import lean_yardstick as L, score8
from scene8 import Scene
for n in sys.argv[1].split(','):
    S=Scene('scenes/%s.json'%n); z,own=score8.refer(S); b=score8.held(S,z['P']); V=np.array(S.hold['V'],float); R=np.array([[0,0],[S.room[0],0],S.room,[0,S.room[1]]],float); j=[2] if V[2] else [0,1]
    i=[S.names.index(k) for k in S.hold['loads']]; k=S.bodies[0].J/S.bodies[0].area
    for h in [float(v) for v in sys.argv[2].split('/')]:
        for off in ((.37,.21),(0.,0.)):
            t=time.time(); T=L.Space([R,S.bodies[0].outline],[S.bodies[0].pose.c],off,h,S.rho0,w=S.old,nk=3,gs=1); C,F=T.solve(V[:,None],1.); F=F[:,0]; Rl=T.solve(np.eye(3))[1]; A=np.linalg.inv((Rl+Rl.T)/2)*np.outer([1,1,k],[1,1,k]); e=100*np.diag(A)/np.diag(z['P'])[i]-100
            print(n,'cells',h,'off',off,'held',np.round(F,2),'ref',np.round(b,2),'vector off %.2f %%'%(100*np.linalg.norm((F-b)[j])/np.linalg.norm(b[j])),'single loads',np.round(e,2),'n',T.n,'%ds'%(time.time()-t),flush=True)
