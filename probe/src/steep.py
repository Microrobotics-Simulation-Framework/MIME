"""How steep the EXACT numbers are in the pose: the exact reference at a pose and at the same pose with one
stored number moved by one ulp, beside the miss of the code under test at that pose."""
import numpy as np
import w2, w3, a2, a3, at2

v, f = w3.box(1.5, 1.0, 0.75)
c = np.array([7.5, 7.0, 6.75])
for ang in (1e-6, 1e-9, 1e-13):
    Q = w3.rot((0, 0, 1), ang)
    x = v @ Q.T + c
    r0 = a3.Ref3(x, f); g = w3.Geo3(v, f, c, Q)
    code = max(max(np.abs(a3.diff(g.dry[a].real, r0.dry[a])).max() for a in range(3)), np.abs(a3.diff(g.S.real, r0.S)).max())
    worst = 0.0; wv = 0.0
    for k in range(8):
        for m in range(3):
            x1 = x.copy(); x1[k, m] += np.spacing(x1[k, m])
            r1 = a3.Ref3(x1, f)
            worst = max(worst, max(max(abs(float(q)) for q in (r1.dry[a] - r0.dry[a]).ravel()) for a in range(3)),
                        max(abs(float(q)) for q in (r1.S - r0.S).ravel()))
            wv = max(wv, max(abs(float(q)) for q in (r1.V[0] - r0.V[0]).ravel()))
    print('STEEP 3-D box face tilted %g: exact faces and area vectors change by up to %.1e when one corner coordinate moves one ulp (volumes %.1e) ; the code is off exact by %.1e' % (ang, worst, wv, code))
rng = np.random.default_rng(22)
for name in ('disc', 'bean'):
    chains, m = at2.bodies(name)
    ps = [p for p in at2.poses(name, 'T', 3, rng, chains)]
    res = {}
    for (cc, phi, tag) in ps:
        key = tag.lstrip('xyminaer-')
        r0 = a2.Ref(chains, cc, np.cos(phi), np.sin(phi)); w, _ = at2.run_w2(chains, m, cc, phi)
        code = max(np.abs(a2.diff(w[q], getattr(r0, q))).max() for q in ('Ldx', 'Ldy', 'Dx', 'Dy'))
        worst = 0.0; wa = 0.0
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            c1 = (cc[0] + dx * np.spacing(cc[0]), cc[1] + dy * np.spacing(cc[1]))
            r1 = a2.Ref(chains, c1, np.cos(phi), np.sin(phi))
            worst = max(worst, max(max(abs(float(q)) for q in (getattr(r1, nm) - getattr(r0, nm)).ravel()) for nm in ('Ldx', 'Ldy', 'Dx', 'Dy')))
            wa = max(wa, max(abs(float(q)) for q in (r1.Ax - r0.Ax).ravel()))
        e = res.setdefault(key, [0.0, 0.0, 0.0]); e[0] = max(e[0], worst); e[1] = max(e[1], wa); e[2] = max(e[2], code)
    for key, e in res.items():
        print('STEEP 2-D %s tip %s over a line: exact faces and wall numbers change by up to %.1e when the centre moves one ulp (areas %.1e) ; the code is off exact by %.1e' % (name, key, *e))
