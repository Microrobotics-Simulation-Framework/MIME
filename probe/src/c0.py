import sys, time, numpy as np, mscene as ms, mref, encl
np.set_printoptions(precision=7, linewidth=170)
O = ms.openset(); q = float(sys.argv[1])
for a in sys.argv[2:]:
    t = time.time(); sc = O[a]; e = encl.Enc(sc, q).run(); t1 = time.time()-t; m = e.m; print('==', a, 'tri', e.nt, 'dof', e.dof_a, e.dof_b, 'res %.1e %.1e div %.1e jump %.1e' % (e.res_a, e.res_b, e.divres, e.jump), 'sec %.0f' % t1)
    for i in range(e.nc):
        if abs(e.Eup[i, i]) > 1e-14: print('  col', i, 'up', -2*e.Eup[i, i], 'lo', -2*e.Elo[i, i], 'red', -2*e.Elo_red[i, i], 'gap %.2e' % (e.gap[i, i]/abs(e.Eup[i, i])))
    r = mref.Ref(sc, .7); print('  ref P', np.diag(r.Pm) if m else '', 'W', r.W, 'F', r.F.ravel(), 'mine F', e.F, flush=True)
