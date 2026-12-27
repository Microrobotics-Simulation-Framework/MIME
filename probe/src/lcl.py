"""small local checks: planted faults; a solver stopped early; shear-dependent fluid"""
import sys, copy, numpy as np, mscene as ms, mref, encl, wscn
np.set_printoptions(precision=5, linewidth=170); d_ = np.diag; O = ms.openset(); w = sys.argv[1]
if w == 'plant':
    sc = O['M_1e1']; M = mref.mesh(sc, 2.)
    for nm, kw in (('none', {}), ('stress 1 %', dict(plant=dict(stress=.01))), ('stress .1 %', dict(plant=dict(stress=.001))), ('load read 2 % low', dict(plant=dict(load=-.02))), ('2 points', dict(nq=2)), ('3 points', dict(nq=3)), ('4 points', dict(nq=4))):
        for a in (0., 300.):
            s = dict(sc, a=a) if a else sc; e = encl.Enc(s, 2., mesh=copy.deepcopy(M), **kw).run(); print('%-18s a %4g' % (nm, a), 'gap/P', d_(e.gap)[:5]/abs(d_(e.Eup)[:5]), 'P up', -2*e.Eup[0, 0], 'lo', -2*e.Elo[0, 0], 'jump %.1e' % e.jump, flush=True)
if w == 'stop':                                                     # flows of exact volume but not the best: truth + r x (another true flow)
    for nm in ('K2_box_gap_p01', 'M_1e2', 'P1_gap_1e3'):
        sc = O[nm]; e = encl.Enc(sc, 2.).run(); nd = e.nd; U = e.U; A = e.AU; P = -2*d_(e.Elo)[:e.m]
        for eps in (.01, .1, .3):
            for i in range(2):
                j = i+1 if i+1 < e.m else 0; s = eps*np.sqrt(e.Eup[i, i]/e.Eup[j, j]); v = U[:, i]+s*U[:, j]; Av = A[:, i]+s*A[:, j]; rig = 0.
                E = e.Eup[i, i]-2*0+0; F = e.Fv[:, i]
                q = -2*e.Eup; work = q[i, i]+s*q[j, i]; en = q[i, i]+2*s*q[i, j]+s*s*q[j, j]; print(nm, i, 'off by %g' % eps, 'work of load %.4f' % (work/P[i]), 'twice work minus energy %.4f' % ((2*work-en)/P[i]), 'energy %.4f' % (en/P[i]))
