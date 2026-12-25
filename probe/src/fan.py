"""piece and face integrals by fans (apex: centroid, or a boundary node), as a ball moves across a lattice
point, a lattice line, a lattice plane in shifts of 1e-6.   python fan.py EVENT LEVEL"""
import sys, json, math
import numpy as np
import cvd as cv

KV = np.array([0.7, 0.4, -0.5])
def ftest(x): return math.exp(float(KV @ x))
GL = np.polynomial.legendre.leggauss(3)
LX = 0.5 * (GL[0] + 1); LW = 0.5 * GL[1]


def cone(P, x, f):
    return sum(w * l * l * f(P + l * (x - P)) for l, w in zip(LX, LW))


def pieces(body, Rm, tr):
    G = dict(arcs=[], edges=[], co={})
    res = cv.cut(body, Rm, tr, 12, geom=G)
    wall = {}
    for it, a, c, jb, kc, pts in G['arcs']:
        b = (a + 1) % 3; cc = (a + 2) % 3
        cell = [0, 0, 0]; cell[b] = jb; cell[cc] = kc
        cell[a] = c; up = tuple(cell); cell[a] = c - 1; lo = tuple(cell)
        for A, B in zip(pts[:-1], pts[1:]):
            wall.setdefault((up, it), []).append((A, B)); wall.setdefault((lo, it), []).append((B, A))
    for it, cell, A, B in G['edges']:
        wall.setdefault((cell, it), []).append((A, B))
    fsegs = {}
    for it, a, c, jb, kc, pts in G['arcs']:
        co = G['co'][it]
        p3 = [cv.rev(co, u, v) for u, v in pts]
        for A, B in zip(p3[:-1], p3[1:]):
            fsegs.setdefault((a, c, jb, kc), []).append((A, B))
    return res, G, wall, fsegs


def face_segs(res, fsegs, a, lev, jb, kc):
    b = (a + 1) % 3; cc = (a + 2) % 3
    out = list(fsegs.get((a, lev, jb, kc), ()))
    def pt(vb, vc):
        p = np.zeros(3); p[a] = lev; p[b] = vb; p[cc] = vc; return p
    for jj, sg in ((jb + 1, 1.0), (jb, -1.0)):
        for z, s in res['lines'].get((cc, lev, jj), ()):
            if z < kc + 1:
                A, B = pt(jj, max(z, kc)), pt(jj, kc + 1)
                out.append((A, B) if s * sg > 0 else (B, A))
    for kk, sg in ((kc, 1.0), (kc + 1, -1.0)):
        for z, s in res['lines'].get((b, kk, lev), ()):
            if z < jb + 1:
                A, B = pt(max(z, jb), kk), pt(jb + 1, kk)
                out.append((A, B) if s * sg > 0 else (B, A))
    return out


def integrate(res, G, wall, fsegs, cell, mode, f):
    """returns (piece integral of f, piece integral of 1, sum of face integrals of f)"""
    faces = []
    for a in range(3):
        b = (a + 1) % 3; cc = (a + 2) % 3
        for lev, o in ((cell[a] + 1, 1.0), (cell[a], -1.0)):
            segs = face_segs(res, fsegs, a, lev, cell[b], cell[cc])
            if not segs: continue
            fa = cv.face(res, a, lev, cell[b], cell[cc])
            if mode == 'centroid':
                if not fa[0] > 0: continue
                ap = np.zeros(3); ap[a] = lev; ap[b] = fa[1] / fa[0]; ap[cc] = fa[2] / fa[0]
            else:
                ap = segs[0][0]
            faces.append((a, lev, o, ap, segs, fa[0]))
    walls = []
    for (c2, it), ch in wall.items():
        if c2 != cell: continue
        if mode == 'centroid':
            ar = sum(A[0] * B[1] - A[1] * B[0] for A, B in ch)
            if ar == 0: continue
            ap = (sum((A[0] + B[0]) * (A[0] * B[1] - A[1] * B[0]) for A, B in ch) / (3 * ar), sum((A[1] + B[1]) * (A[0] * B[1] - A[1] * B[0]) for A, B in ch) / (3 * ar))
        else:
            ap = ch[0][0]
        walls.append((G['co'][it], ap, ch))
    def wtris():
        for co, ap, ch in walls:
            for A, B in ch:
                al = 0.5 * ((A[0] - ap[0]) * (B[1] - ap[1]) - (A[1] - ap[1]) * (B[0] - ap[0]))
                if al == 0.0: continue
                for (u, v) in ((0.5 * (ap[0] + A[0]), 0.5 * (ap[1] + A[1])), (0.5 * (A[0] + B[0]), 0.5 * (A[1] + B[1])), (0.5 * (ap[0] + B[0]), 0.5 * (ap[1] + B[1]))):
                    x = cv.rev(co, u, v)
                    N = np.cross(co[1] + 2 * co[3] * u + co[4] * v, co[2] + co[4] * u + 2 * co[5] * v)
                    yield al / 3, x, N
    def ftris():
        for a, lev, o, ap, segs, A0 in faces:
            for A, B in segs:
                al = 0.5 * np.cross(A - ap, B - ap)[a]
                if al == 0.0: continue
                for x in (0.5 * (ap + A), 0.5 * (A + B), 0.5 * (ap + B)):
                    yield al / 3, x, a, lev, o
    if mode == 'centroid':
        sw = 0.0; sx = np.zeros(3)
        for w, x, N in wtris():
            ww = w * np.linalg.norm(N); sw += ww; sx += ww * x
        for w, x, a, lev, o in ftris():
            sw += w; sx += w * x
        if sw == 0: return 0.0, 0.0, 0.0
        P = sx / sw
    else:
        P = faces[0][3] if faces else (cv.rev(walls[0][0], *walls[0][1]) if walls else None)
        if P is None: return 0.0, 0.0, 0.0
    I = 0.0; V = 0.0; Ff = 0.0
    for w, x, N in wtris():
        h = float((x - P) @ N)
        I += w * h * cone(P, x, f); V += w * h / 3
    for w, x, a, lev, o in ftris():
        h = (lev - P[a]) * o
        I += w * h * cone(P, x, f); V += w * h / 3
        Ff += w * f(x)
    return I, V, Ff


def main():
    event, level = sys.argv[1], int(sys.argv[2])
    if len(sys.argv) > 3:
        cv.NCH = int(sys.argv[3])
    body = cv.make_body('ball', level)
    rng = np.random.default_rng(5)
    Rm, _ = cv.rand_pose(rng)
    tr0 = np.array([0.013, -0.021, 0.017])
    if event == 'point':
        d = -np.array([2.0, 1.0, 1.0]) / math.sqrt(6.0)
        def inside(t):
            res = cv.cut(body, Rm, tr0 + t * d, 12)
            return sum(s for z, s in res['lines'].get((2, 2, 1), ()) if z < 1) > 0.5
        lo, hi = 0.0, 0.3
    elif event == 'line':
        d = -np.array([2.0, 1.0, 0.0]) / math.sqrt(5.0)
        def inside(t):
            res = cv.cut(body, Rm, tr0 + t * d, 12)
            return len(res['lines'].get((2, 2, 1), ())) > 0
        lo, hi = 0.0, 0.6
    else:
        d = np.array([-1.0, 0.0, 0.0])
        def inside(t):
            res = cv.cut(body, Rm, tr0 + t * d, 12)
            return any(c[0] >= 2 for c in res['W'])
        lo, hi = 0.0, 1.0
    assert inside(lo) and not inside(hi)
    for _ in range(46):
        m = 0.5 * (lo + hi)
        if inside(m): lo = m
        else: hi = m
    tstar = lo
    print(json.dumps(dict(event=event, level=level, tstar=tstar, bracket=hi - lo)), flush=True)
    series = {}
    ks = list(range(-16, 17))
    for k in ks:
        res, G, wall, fsegs = pieces(body, Rm, tr0 + (tstar + k * 1e-6) * d)
        for cell in res['W']:
            R, sc = cv.cell_sums(res, cell)
            Vex = (R[1, 0] + R[2, 1] + R[3, 2]) / 3
            row = [Vex]
            for mode in ('centroid', 'node'):
                I, V, Ff = integrate(res, G, wall, fsegs, cell, mode, ftest)
                row += [I, V, Ff]
            series.setdefault(cell, {})[k] = row
    out = []
    for cell, sr in series.items():
        if len(sr) < len(ks):
            continue          # the piece is born or dies inside the sweep: listed apart below
        a = np.array([sr[k] for k in ks])
        rec = dict(cell=cell, V=float(a[:, 0].mean()))
        for name, o in (('centroid', 1), ('node', 4)):
            ev = a[:, o + 1] - a[:, 0]                # fan volume minus exact volume
            rec[name] = dict(verr=float(np.abs(ev).max()), verr_step=float(np.abs(np.diff(ev)).max()),
                             I_d2=float(np.abs(np.diff(a[:, o], 2)).max()), F_d2=float(np.abs(np.diff(a[:, o + 2], 2)).max()))
        rec['V_d2'] = float(np.abs(np.diff(a[:, 0], 2)).max())
        out.append(rec)
    out.sort(key=lambda r: -max(r['centroid']['verr_step'], r['node']['verr_step']))
    for r in out[:12]:
        print(json.dumps(r), flush=True)
    agg = {}
    for name in ('centroid', 'node'):
        agg[name] = dict(worst_verr=max(r[name]['verr'] for r in out), worst_verr_step=max(r[name]['verr_step'] for r in out),
                         worst_I_d2=max(r[name]['I_d2'] for r in out), worst_F_d2=max(r[name]['F_d2'] for r in out),
                         cells_step_over_1e7=sum(1 for r in out if r[name]['verr_step'] > 1e-7))
    agg['worst_V_d2'] = max(r['V_d2'] for r in out); agg['cells'] = len(out)
    born = [c for c, sr in series.items() if len(sr) < len(ks)]
    bb = []
    for c in born:
        sr = series[c]
        kk = sorted(sr)
        bb.append(dict(cell=c, shifts=len(kk), V_max=max(sr[k][0] for k in kk),
                       centroid_verr=max(abs(sr[k][2] - sr[k][0]) for k in kk), node_verr=max(abs(sr[k][5] - sr[k][0]) for k in kk)))
    print(json.dumps(dict(summary=agg, born_or_dying=bb)), flush=True)


main()
