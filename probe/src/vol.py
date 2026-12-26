"""net flow (true: 0) through whole lines across a closed room, bodies counted with their rigid speed; and through lines from wall to body in a film. python vol.py FORM H"""
import sys, json, numpy as np, near, fresh, iface
fm, h = sys.argv[1], float(sys.argv[2]); F = near.FORMS[fm](); g, w = np.polynomial.legendre.leggauss(6); r = np.random.default_rng([fresh.SEED, 77])
for key in ('level:.1', 'level:.5', 'level:1.', 'level:1.5', 'turn:.3', 'turn:1.2', 'plate:.5', 'disc:1.', 'corner3:.8', 'p0', 'p2', 'p5'):
    sc, off = fresh.get(key); H = np.array(sc['wall']['hull']).max(0); n = 800; pt = np.concatenate([(k+(g+1)/2)/n for k in range(n)]); W = np.tile(w/2, n)/n; xs, ys = r.uniform(.3, H[0]-.3, 12), r.uniform(.05, H[1]-.3, 12); X = np.concatenate([np.stack([0*pt+x, pt*H[1]], 1) for x in xs]+[np.stack([pt*H[0], 0*pt+y], 1) for y in ys])
    for a in (0., 1e4):
        E, V = F.near(sc, np.zeros((1, 3)), off, h, np.eye(3)[:, None].tolist(), [None]*3, a, X); m = len(pt); q = np.array([[V[j, k*m:(k+1)*m, 0 if k < 12 else 1]@W*(H[1] if k < 12 else H[0]) for k in range(24)] for j in range(3)]); print(fm, 'h', h, key, 'a %g' % a, 'net flow through 24 lines, largest a motion', np.abs(q).max(1).round(5), 'root mean square', np.sqrt((q**2).mean(1)).round(5), flush=True)
