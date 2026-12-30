"""a soft body only shifted and turned: does its store gain strain? (places carried by the march's 4-stage rule through a rigid motion)"""
import numpy as np, march as W, mov, soft_scenes as Z
for case, turn, steps in (('mid', .5, 20), ('mid', .5, 200), ('swim', 3., 60)):
    s = mov.Soft(Z.C[case]['bodies'][0], [max(7, int(np.ceil(z/.17))) for z in Z.C[case]['bodies'][0]['h']]); x = s.x; g = 1./steps; c = np.array([4., 3.]); V = np.array([.8, .1, turn])
    if case == 'swim': X = s.g.X; k = .5; x = np.stack([np.sin(k*X[:, 0])*(1/k-X[:, 1]), 1/k-np.cos(k*X[:, 0])*(1/k-X[:, 1])], 1)+c   # a bent sheet
    F = s.g.slopes(x); C0 = np.einsum('nki,nkj->nij', F, F)
    for i in range(steps): x = W.ride(x, lambda Y, tau: W.rigid(V, Y-c-(i*g+tau)*V[:2]), 0., g, back=False)
    F = s.g.slopes(x); print(case, 'turn', turn, 'steps', steps, 'largest strain gained %.1e' % abs(np.einsum('nki,nkj->nij', F, F)-C0).max(), 'rest place found again to %.1e' % abs(s.rest(x, x)-s.g.X).max())
