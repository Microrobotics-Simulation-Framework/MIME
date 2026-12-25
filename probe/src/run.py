"""run.py MODE OUT args: modes pose, birth, layer, film, slot (see the functions)"""
import json, sys, time
import numpy as np
from geom import Ell, Poly, Scene
from form import Model
import prec

O0 = (0.013, 0.987, 0.021, 0.979)


def rect(cx, cy, a, b, th):
    c, s = np.cos(th), np.sin(th)
    return Poly([(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))])


def shape(seed):
    """seed % 3: disc, ellipse, turned box; places keep at least 0.13 from the walls"""
    r = np.random.default_rng(1000 + seed)
    k = seed % 3
    a = r.uniform(0.13, 0.2)
    b = a if k == 0 else a * r.uniform(0.5, 0.95)
    th = 0.0 if k == 0 else r.uniform(0, np.pi)
    q = a if k == 0 else np.hypot(a, b)
    cx, cy = r.uniform(O0[0] + 0.13 + q, O0[1] - 0.13 - q), r.uniform(O0[2] + 0.13 + q, O0[3] - 0.13 - q)
    return k, (cx, cy, a, b, th)


def body(k, p):
    return rect(*p) if k == 2 else Ell(p[:2], *p[2:])


def rec(m, tie, smo=(), fo=None, load=0, **kw):
    t = time.time()
    s = m.solve(tie, keep=bool(smo))
    o = dict(kw, tie=tie, A=s['A'].tolist(), T=s['tie'].tolist(), n=sum(s['n']), rows=s['rows'], cut=s['cut'], low=min(s['low']), rowlow=s['rowlow'][:3], res=s['res'], nf=m.nf)
    for q in smo:
        o[q] = prec.steps(m, s, q, load)
    o['sec'] = round(time.time() - t, 1)
    print(json.dumps(o), file=fo, flush=True)
    return s['A']


def main():
    mode, fo = sys.argv[1], open(sys.argv[2], 'a')
    a = sys.argv[3:]
    if mode == 'pose':                       # pose OUT N seeds ties face smoothers
        N, ties, face = int(a[0]), a[2].split(','), int(a[3])
        smo = a[4].split(',') if len(a) > 4 else ()
        lo, hi = [int(v) for v in a[1].split('-')]
        for sd in range(lo, hi):
            k, p = shape(sd)
            m = Model(Scene(O0, [body(k, p)], 1 / N), face=bool(face & 1), bub=bool(face & 2))
            for t in ties:
                rec(m, t, smo, fo, mode=mode, N=N, seed=sd, kind=k, p=p, face=face)
    if mode == 'birth':                      # birth OUT N seeds ties face s: a lattice vertex leaves the body (disc, ellipse), or a side of a box a line
        N, ties, face = int(a[0]), a[2].split(','), int(a[3])
        lo, hi = [int(v) for v in a[1].split('-')]
        for sd in range(lo, hi):
            r = np.random.default_rng(5000 + sd)
            k = 3 if sd >= 100 else sd % 3       # 100 up: a side parallel to the lattice
            for s in [float(v) for v in a[4].split(',')]:
                E = {t: [] for t in ties}
                al, q = r.uniform(0, 2 * np.pi), r.uniform(0.3, 0.7, 2)
                rr = np.random.default_rng(7000 + sd)
                al, u, v, w = rr.uniform(0, 2 * np.pi), rr.uniform(0.14, 0.2), rr.uniform(0.6, 0.95), rr.uniform(0, 1, 2)
                nr = []
                for z in (-3, -1, 1, 3):
                    e = z * s / N
                    if k == 3:                # axis-parallel box; its upper side passes a lattice line downwards
                        l = N // 2 + 1
                        top = l / N - e
                        x0, x1 = (2 + 0.2 + 0.6 * w[0]) / N, (N - 3 + 0.2 + 0.6 * w[1]) / N
                        b = Poly([(x0, 0.3), (x1, 0.3), (x1, top), (x0, top)])
                    elif k == 2:              # turned box, the vertex on one of its sides
                        th = (0.1 + 0.8 * w[0]) * np.pi / 2
                        g0 = np.array([np.cos(th), np.sin(th)])
                        c0 = np.round(np.array([0.5, 0.5]) * N) / N - g0 * (u + e) - np.array([-g0[1], g0[0]]) * (w[1] - 0.5) * u
                        b = rect(c0[0], c0[1], u, u * v, th)
                    else:                     # the vertex at angle al of the body, moved along the normal by e
                        aa, bb = u, (u if k == 0 else u * v)
                        th = 0.0 if k == 0 else np.pi * w[0]
                        n = np.array([aa * np.cos(al), bb * np.sin(al)])
                        g = np.array([np.cos(al) / aa, np.sin(al) / bb])
                        g /= np.hypot(*g)
                        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                        c0 = np.array([0.5, 0.5]) - Q @ n
                        vx = np.round(np.array([0.5, 0.5]) * N) / N
                        g0 = Q @ g
                        b = Ell(vx - Q @ n - e * g0, aa, bb, th)
                    m = Model(Scene(O0, [b], 1 / N), face=bool(face & 1), bub=bool(face & 2))
                    nr.append(m.nrow)
                    for t in ties:
                        E[t].append(m.solve(t)['A'])
                for t in ties:
                    for d in (0, 1):
                        A = [q[d, d] for q in E[t]]
                        j = (A[2] - A[1]) - 0.5 * ((A[3] - A[2]) + (A[1] - A[0]))
                        print(json.dumps(dict(mode=mode, N=N, seed=sd, kind=k, s=s, tie=t, face=face, dir=d, A=A, step=abs(j) / A[1],
                                              slope=((A[3] - A[2]) - (A[1] - A[0])) / (2 * s) / A[1], rate=(A[3] - A[2]) / (2 * s) / A[1], rows=nr)), file=fo, flush=True)
    if mode == 'mfs':                        # mfs OUT gaps: references for the film scene
        from ref2 import ref
        for g in [float(v) for v in a[0].split(',')]:
            q = [ref(O0, (0.47, 0.021 + g + 0.2), 0.2, 0.2, 0.0, *z) for z in ((160, 110, .4), (220, 140, .4), (300, 160, .3))]
            q.sort(key=lambda v: v[1])
            print(json.dumps(dict(mode=mode, g=g, A=q[0][0].tolist(), wall=[v[1] for v in q], spread=float(abs(q[1][0] - q[0][0]).max()))), file=fo, flush=True)
    if mode in ('layer', 'lcorn'):                      # layer OUT N es ties face smoothers: one outer wall (lcorn: two, e and 3 e) outside a lattice line
        N, ties, face = int(a[0]), a[2].split(','), int(a[3])
        smo = a[4].split(',') if len(a) > 4 else ()
        for e in [float(v) for v in a[1].split(',')]:
            q = 1.0 / N
            O = (0.013, 0.987, q - e * q, 0.979) if mode == 'layer' else (q - e * q, 0.987, q - 3 * e * q, 0.979)
            m = Model(Scene(O, [Ell((0.47, 0.44), 0.2, 0.2)], q), face=bool(face & 1), bub=bool(face & 2))
            for t in ties:
                rec(m, t, smo, fo, mode=mode, N=N, e=e, face=face)
    if mode in ('film', 'slot'):             # film OUT N gaps(cells) ties face smoothers seed: disc over the lower wall; slot: flat box over it
        N, ties, face = int(a[0]), a[2].split(','), int(a[3])
        smo = [v for v in a[4].split(',') if v] if len(a) > 4 else ()
        L = float(a[5]) if len(a) > 5 else 0.2
        off = float(a[6]) if len(a) > 6 else 0.021
        for e in [float(v) for v in a[1].split(',')]:
            g = e / N if e > 0 else -e       # negative: the gap itself
            O = (0.013, 0.987, off, 0.979)
            if mode == 'film':
                sc = Scene(O, [Ell((0.47, off + g + L), L, L)], 1 / N, focus=[(0, 0.47, np.sqrt(2 * L * g))])
            else:
                sc = Scene(O, [Poly([(0.47 - L, off + g), (0.47 + L, off + g), (0.47 + L, off + g + 0.3), (0.47 - L, off + g + 0.3)])], 1 / N)
            m = Model(sc, face=bool(face & 1), bub=bool(face & 2))
            for t in ties:
                rec(m, t, smo, fo, mode=mode, N=N, e=e, g=g, L=L, off=off, face=face, load=1)


if __name__ == '__main__':
    main()
