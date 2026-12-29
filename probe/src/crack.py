"""is a mesh whole? edges held by one triangle only that are not on the room's walls = tears.   crack.py mine|con scene ..."""
import sys; w = sys.argv[1] if __name__ == '__main__' else 'con'
if w == 'mine': from att import *
else: from con import *
def tears(M): p, e, _ = M; u, c = np.unique(np.sort(np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]]), 1), axis=0, return_counts=True); z = p[u[c == 1]]; m = lambda v, a: (abs(z[:, :, v]-a) < 1e-9).all(1); k = ~(m(0, 0) | m(0, 8.) | m(1, 0) | m(1, 6.)); return int(k.sum()), int((c > 2).sum()), float(np.hypot(*(z[k][:, 0]-z[k][:, 1]).T).max()) if k.any() else 0.
if __name__ == '__main__':
    for t in sys.argv[2:]:
        try:
            r = build(t, {}) if w == 'mine' else build(t, 1., {}); print(t, [tears(msh(r, t, {}, q, 2) if w == 'mine' else msh(r, q, 2)) for q in (1.5, 1.)], flush=True)
        except Exception as ex: print(t, repr(ex)[:80])
