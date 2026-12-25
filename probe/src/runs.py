"""runs.py OUT KIND ARGS: tables of the velocity beside a slot's mouth, coarse form against the fitted reference on the same points."""
import sys, json, time, numpy as np
from cut2 import *
FORMS = dict(P=dict(), one=dict(split=False), bub=dict(bub=True), M=dict(rows='M'), g=dict(gauge=True), gd=dict(gauge=True, gd=100.), Pd=dict(gd=100.), n=dict(mat=True), gn=dict(gauge=True, mat=True), Pk=dict(piece=True), gk=dict(gauge=True, piece=True), gk10=dict(gauge=True, gd=10., piece=True), g10=dict(gauge=True, gd=10.))
L0 = .4


def scene(e, N=8, off=.64, side='wall', ys=None, xs=None, H=None, kind='int', fine=.25, h=.125, r=1.7):
    """slots e*h wide; the upper mouth lies off cells above a lattice line; side 'wall': the slot runs along the room's wall, 'mid': between the box and a slab, inside a cell"""
    g = e * h; top = .625 + off * h; bot = top - L0; a = 0 if side == 'wall' else .5 * h; B = [(a + g, 1 - a - g, bot, top)]
    if a: B += [(0., a, bot, top), (1 - a, 1., bot, top)]
    return Scene(B, N, xs=xs, ys=ys, hmin=min(g * fine, .02), r=r, hmax=.05, H=H, kind=kind, meas=8), g, top


def far(sc, F, T, e, top, h=.125, a=0.):
    """largest point error, over the speed 1, at points farther than d from the mouth's centre and above it"""
    X, Y = sc.X, sc.Y; x0 = a + .5 * e * h; r = np.hypot(np.minimum(abs(X - x0), abs(1 - X - x0)), Y - top); er = np.sqrt(((F.u - T.u)**2).sum(0)); v = np.sqrt((T.u**2).sum(0)); return [[float(er[m].max()), float(v[m].max())] for d in (.25, .5, 1., 2.) for m in [(r > d * h) & (Y > top) & (X < .5)]]


def compare(sc, T, G, top, e, a=0.):
    mt, mg = means(T), means(G); j0 = int(np.floor(top * 8 + 1e-9)); i0 = int(a * 8); out = []
    for k in range(3):                                          # ring k: cells k away from the cell at the mouth, above it
        z = [c for c in mt if c[1] >= j0 and max(abs(c[0] - i0), c[1] - j0) == k and c[0] < 4]; E = [float(np.hypot(*(mg[c][0] - mt[c][0]))) for c in z]; V = [float(np.hypot(*mt[c][0])) for c in z]; w = int(np.argmax([p / max(q, 1.) for p, q in zip(E, V)])); out.append(dict(rel=E[w] / max(V[w], 1.), err=E[w], true=V[w], rms=max(mg[c][2] for c in z), rmst=max(mt[c][2] for c in z)))
    return out


def one(rec, sc, T, fe, top, e, forms, a=0., conv=None, tag=()):
    for f in forms:
        t = time.time(); r = dict(rec, form=f)
        try:
            c = Cut(sc, **FORMS[f]).solve(); G = c.field(); D = [G.u - T.u, G.du - T.du]; r.update(R=fe.R, ratio=float(c.R / fe.R), enerr=float(c.en(D[1], D[1]) / fe.R), rings=compare(sc, T, G, top, e, a), far=far(sc, G, T, e, top, a=a), res=float(c.res), rows=c.rowerr, n=c.n, bits=c.nb, div=float(np.sqrt((sc.W * (G.du[0, 0] + G.du[1, 1])**2).sum() / fe.R)))
            u = sc.W * ((D[0])**2).sum(0); m = sc.Y > top; r['mom'] = float(np.sqrt(u[m].sum() / (sc.W * (T.u**2).sum(0))[m].sum()))
        except Exception as x: r['fail'] = repr(x)[:200]
        r['s'] = time.time() - t; RES.append(r); q = r.get('rings')
        print(rec, f, 'fail ' + r['fail'] if 'fail' in r else 'force %.4f enerr %.1e div %.1e | rel err of cell mean, ring 0, 1, 2: %.3g %.3g %.3g | rms ring 1 %.3g (true %.3g) | mom %.2g res %.0e' % (r['ratio'], r['enerr'], r['div'], q[0]['rel'], q[1]['rel'], q[2]['rel'], q[1]['rms'], q[1]['rmst'], r['mom'], r['res']), flush=True)


RES = []
def fl(s): return [float(x) for x in s.split(',')]


def main():
    out, kind = sys.argv[1:3]; A = sys.argv[3:]
    if kind == 'map':                                            # widths offsets side forms [weight kind]
        for e in fl(A[0]):
            for off in fl(A[1]):
                a = 0 if A[2] == 'wall' else .0625; sc, g, top = scene(e, off=off, side=A[2], kind=A[4] if len(A) > 4 else 'int'); fe = FE(sc).solve(); T = fe.field(); one(dict(e=e, off=off, side=A[2], w=sc.kind), sc, T, fe, top, e, A[3].split(','), a)
    if kind == 'ref':                                            # reference against finer grids
        for e in fl(A[0]):
            m = {}
            for f, r, nq in ((.25, 1.7, 4), (.12, 1.35, 5)): sc, g, top = scene(e, fine=f, r=r); sc = Scene(sc.boxes, 8, hmin=g * f, r=r, hmax=.05 if f == .25 else .03, nq=nq, meas=8); fe = FE(sc).solve(); m[f] = (fe.R, means(fe.field()), sc.ne)
            p, q = m[.25], m[.12]; d = max(float(np.hypot(*(p[1][c][0] - q[1][c][0]))) for c in p[1] if c[1] >= 5); RES.append(dict(e=e, R=q[0], dR=p[0] / q[0] - 1, dmean=d, ne=[p[2], q[2]])); print(RES[-1], flush=True)
    if kind == 'h':                                              # one physical slot, uniform lattices; weight length follows the lattice (own) or stays (fix)
        for e in fl(A[0]):
            for N in map(int, A[1].split(',')):
                for H in A[3].split(','): sc, g, top = scene(e, N=N, off=fl(A[4])[0] if len(A) > 4 else .64, H=1 / N if H == 'own' else .125); fe = FE(sc).solve(); T = fe.field(); one(dict(e=e, N=N, H=H, off=.64 if len(A) < 5 else fl(A[4])[0]), sc, T, fe, top, e, A[2].split(','))
    if kind == 'grade':                                          # leaves of size l at the mouth, doubling away from it; the weight length stays 1/8. aim 'in': mouth inside a leaf, 'on': a line at the mouth
        for e in fl(A[0]):
            for lv in map(int, A[1].split(',')):
                for aim in A[3].split(','):
                    top = .625 + .64 * .125
                    def lines(c):                                # dyadic leaves: split while the leaf's distance to c is under its size
                        q = [(k / 8, (k + 1) / 8) for k in range(8)]; o = []
                        while q:
                            a, b = q.pop(); d = min(max(max(a - z, z - b), 0) for z in c); (o.append((a, b)) if (b - a) < .125 * 2.**-lv * 1.5 or d > (b - a) * .999 else q.extend([(a, .5 * (a + b)), (.5 * (a + b), b)]))
                        return np.unique([z for p in o for z in p])
                    ys = lines([top, top - L0]); xs = lines([0., 1.])
                    if aim == 'on': ys = np.unique(np.r_[[z for z in ys if min(abs(z - top), abs(z - top + L0)) > .3 * .125 * 2.**-lv], top, top - L0])
                    sc, g, top = scene(e, xs=xs, ys=ys, H=.125); fe = FE(sc).solve(); T = fe.field(); one(dict(e=e, lv=lv, aim=aim, cells=[len(xs) - 1, len(ys) - 1]), sc, T, fe, top, e, A[2].split(','))
    if kind == 'inert':                                          # Reynolds a cell; frozen instant in the box's frame, skew transport
        for e in fl(A[0]):
            sc, g, top = scene(e, off=fl(A[3])[0], fine=.25 if e < .5 else .1, r=1.5); fe = FE(sc)
            for Re in fl(A[1]):
                def pic(step, get, n=60):
                    x = get(step(None)); r0 = None; h = []
                    if Re == 0: return x, [0.]
                    for k in range(n):
                        a = (Re / .125) * (x.u - np.array([0., 1.])[:, None, None]); y = get(step(a)); d = float(np.sqrt((sc.W * ((y.u - x.u)**2).sum(0)).sum() / (sc.W * (y.u**2).sum(0)).sum())); h.append(d); x = y if k < 12 else Field(sc, .5 * (x.u + y.u), .5 * (x.du + y.du))
                        if d < 1e-7: break
                    return y, h
                T, ht = pic(lambda a: fe.solve(None if a is None else fe.conv(a)), lambda f: f.field()); Rt = fe.R; mt = means(T)
                for f in A[2].split(','):
                    c = Cut(sc, **FORMS[f])
                    try:
                        G, hg = pic(lambda a: c.solve(a), lambda q: q.field()); m = sc.Y > top; D = G.u - T.u; r = dict(e=e, Re=Re, form=f, off=fl(A[3])[0], Rt=Rt, R=float(c.R), mom=float(np.sqrt((sc.W * (D**2).sum(0))[m].sum() / (sc.W * (T.u**2).sum(0))[m].sum())), rings=compare(sc, T, G, top, e), itt=[len(ht), ht[-1]], itc=[len(hg), hg[-1]])
                        flux = lambda F: [float((sc.W * F.u[1] * F.u[1])[(sc.mc[:, 1] == j)].sum() * 8) for j in (6, 7)]; r['yflux'] = [flux(T), flux(G)]
                    except Exception as x: r = dict(e=e, Re=Re, form=f, fail=repr(x)[:200], itt=[len(ht), ht[-1]])
                    RES.append(r); print({k: v for k, v in r.items() if k != 'rings'}, [round(q['rel'], 4) for q in r.get('rings', [])], flush=True)
    if kind == 'dye':                                            # particles in the box's frame, from above the box, down through the slot
        for e in fl(A[0]):
            sc, g, top = scene(e, off=fl(A[2])[0]); fe = FE(sc).solve(); fs = [('ref', fe)] + [(f, Cut(sc, **FORMS[f]).solve()) for f in A[1].split(',')]; n = 200; xs = np.linspace(.02, .48, n); bx = sc.boxes[0]; end = {}
            for nm, F in fs:
                x, y = xs.copy(), np.full(n, .93); t = np.zeros(n); live = np.ones(n, bool); lost = np.zeros(n, bool); T1 = np.full(n, np.nan)
                for k in range(6000):
                    i = np.flatnonzero(live)
                    if not len(i): break
                    v = lambda a, b: F.at(np.clip(a, 1e-9, 1 - 1e-9), np.clip(b, 1e-9, 1 - 1e-9)) - np.array([0., 1.])[:, None]
                    gap = np.minimum(np.where(y[i] > bx[3], np.hypot(np.maximum(bx[0] - x[i], 0), y[i] - bx[3]), 1.), x[i]); u = v(x[i], y[i]); sp_ = np.hypot(*u) + 1e-9; size = np.where(y[i] > bx[3], np.maximum(np.minimum(np.hypot(x[i] - .5 * g, y[i] - bx[3]), .1), g), g * .5 + np.minimum(bx[3] - y[i], y[i] - bx[2]).clip(0) * .3); dt = np.minimum(.12 * size / sp_, .02)
                    k2 = v(x[i] + .5 * dt * u[0], y[i] + .5 * dt * u[1]); k3 = v(x[i] + .5 * dt * k2[0], y[i] + .5 * dt * k2[1]); k4 = v(x[i] + dt * k3[0], y[i] + dt * k3[1]); x[i] += dt / 6 * (u[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y[i] += dt / 6 * (u[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); t[i] += dt
                    a, b = x[i], y[i]; hit = (a <= 0) | (b >= 1) | (a >= 1) | ((a > bx[0]) & (a < bx[1]) & (b > bx[2]) & (b < bx[3])); ok = (b <= bx[2]) & ~hit; T1[i[ok]] = t[i[ok]]; live[i[ok | hit]] = False; lost[i[hit]] = True; live[i[t[i] > 3]] = False
                end[nm] = T1; p = np.isfinite(T1); q = p & np.isfinite(end['ref']); r = dict(e=e, form=nm, through=float(p.mean()), hit=float(lost.mean()), stay=float((~p & ~lost).mean()), median=float(np.median(T1[p])) if p.any() else None, off=float(np.median(abs(T1[q] / end['ref'][q] - 1))) if q.any() else None, worst=float(np.max(abs(T1[q] / end['ref'][q] - 1))) if q.any() else None); RES.append(r); print(r, flush=True)
    json.dump(RES, open(out, 'w'))


main()
