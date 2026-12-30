"""control: a long bar in 3-D, middle part only: (drag of a longer bar - drag of a shorter one) / difference of lengths, same ends, against the plane scene 'box' in a room 5 x 4 (made by plane3.py)"""
import sys; sys.path.insert(0, 'r8tst'); import form3 as f3, numpy as np; from scene3 import Scene3
z = np.array(eval(sys.argv[1])); cell = float(sys.argv[2]); R = {}
for L in (8., 11.):
    Y = L+3; c = [2.55, Y/2, 2.05]; v = 1.6*L*1.2; O = np.zeros((3, 3)).tolist(); e = np.eye(3)/v; ld = [dict(name='xyz'[a]+'push', parts=[dict(on='body', f0=e[a].tolist(), A=O, c=c)]) for a in range(3)]
    for a in range(3): A = np.array([np.cross(np.eye(3)[a], np.eye(3)[k]) for k in range(3)]).T/v; ld.append(dict(name='xyz'[a]+'turn', parts=[dict(on='body', f0=[0, 0, 0], A=A.tolist(), c=c)]))
    S = Scene3(dict(name='bar%d' % L, kind='bar', room=[5, Y, 4], al=0, bodies=[dict(name='body', shape='box', ratio='rigid', c=c, rho=0, half=[.8, L/2, .6])], loads=ld)); r = f3.solve(S, cell); T = np.stack([S.resultant(j, 0) for j in range(6)], 1); M = np.linalg.solve(T.T, np.linalg.solve(T.T, r['P'].T).T); R[L] = np.linalg.inv(M)      # P = T' M T
D = (R[11.]-R[8.])/3; D = D[np.ix_([0, 2, 4], [0, 2, 4])]; z[2] /= 1/3; z[:, 2] /= 1/3; q = np.linalg.inv(z); print('drag a length, bar', np.diag(D).round(5), 'plane', np.diag(q).round(5), 'off %', (100*np.diag(D)/np.diag(q)-100).round(2), 'mobility off %', (100*np.diag(np.linalg.inv(D))/np.diag(z)-100).round(2), flush=True)
