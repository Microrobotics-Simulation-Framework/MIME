"""control of open ends: a straight channel (closed law: resistance grows by 12 a unit length), and the signs with a body in it"""
import numpy as np, ref, iface
from iface import *
def run(sc, pts): return ref.rest(sc, .5, pts=np.array(pts, float), p=6, eps=.02)
for phi in (0., .43, 2.5):
    q = []
    for L in (6., 9.):
        sc = turned(scene('', '', wall(rect(0, 0, L, 1.), ends=[LEFT(1.), RIGHT(L, 1.)]), []), phi, (0, 0)); m = move([[L / 2, .5]], (0, 0), (0, 0, phi)); r = run(sc, m); q.append(r['R'][0, 0]); e = np.array([np.cos(phi), np.sin(phi)]); v = r['u'][:, 0] @ e
        print('turn %.2f L %g: inflow at end 0 %+.6f, at end 1 %+.6f; middle speed towards end 1 over 1.5 x mean %+.9f; end 1 pushes %+.6f' % (phi, L, r['R'][0, 0], r['R'][1, 0], v[0] / 1.5 / q[-1], v[1]))
    print('   resistance a unit length %.9f (law 12)' % ((1 / q[1] - 1 / q[0]) / 3))
    sc = turned(scene('', '', wall(rect(0, 0, 6., 2.), ends=[LEFT(2.), RIGHT(6., 2.)]), [disc((3., 1.1), .5)]), phi, (0, 0)); R = run(sc, move([[1., 1.]], (0, 0), (0, 0, phi)))['R']; C = np.array([e, [-e[1], e[0]]])
    print('   body pushed to end 1: inflow at end 0 %+.6f, end 1 %+.6f; pressure at end 0, body still: force on the fluid %s; largest |R_bp + R_pb| %.1e' % (*(R[3:, :2] @ e), np.array2string(C @ R[:2, 3], precision=6), abs(R[:3, 3:] + R[3:, :3].T).max()), 'sum of inflows %.1e' % abs(R[3:].sum(0)).max())
