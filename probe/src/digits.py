"""what double precision allows as a gap closes: python digits.py out.json "scene h deg gap gap .../..."
soft = both bodies moving together (no film is squeezed), hard = the largest single entry; against the ridge."""
import sys, json, numpy as np
import flat, solve
from scenes import make
fo = open(sys.argv[1], 'a')
for c in ' '.join(sys.argv[2:]).split('/'):
    c = c.split(); ang = float(c.pop()[1:]) if c[-1][0] == 'a' else 0.; name, h, deg = c[0], float(c[1]), c[2]
    for g in map(float, c[3:]):
        sc, _ = make(name, g); s = flat.Flat(sc.placed(ang, (.1, .2)), h, tuple(int(q) for q in deg)); out = {}; nb = s.nt // 3; cen = np.array(sc.centres) @ np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
        G = []                                   # everything as one rigid body about the first centre: x, y, turn
        for m in range(3):
            q = np.zeros(s.nt)
            for b in range(nb):
                d = cen[b] - cen[0]; q[3 * b:3 * b + 3] = [(1, 0, 0), (0, 1, 0), (-d[1], d[0], 1)][m]
            G.append(q)
        G = np.array(G); G[:2] = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]) @ G[:2]
        for rh in (0, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-8):
            A = solve.ladder(s, 1, 1e-24, rh)[0][0]
            for i, (a, b, p, R, T) in enumerate(A.loc): A.loc[i] = (a, b, p, R, np.hstack([T, T @ G.T]))
            A.nt = s.nt + 3; f = A.factor().force; out[rh] = np.diag(f).tolist()
        r = dict(name=name, g=g, h=h, k='f' + deg, ang=ang, n=s.n, np=s.np, rows=out); fo.write(json.dumps(r) + '\n'); fo.flush(); b = np.array(out[1e-14]); print(name, h, deg, 'gap %g' % g, 'n', s.n, 'hard %.12g soft' % b[:s.nt].max(), ['%.10g' % x for x in b[s.nt:]])
        for rh, v in out.items(): v = np.array(v); print('   %g: hard %.1e soft' % (rh, (np.abs(v / b - 1)[:s.nt]).max()), ['%.1e' % x for x in v[s.nt:] / b[s.nt:] - 1], flush=True)
