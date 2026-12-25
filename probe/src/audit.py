"""every event on a random straight path of a convex body through the leaf mesh, at rest (steady drag at each pose):
size of the force's step J(s) = 2 D(s) - D(2s), D(s) = F(+s) - F(-s), relative to |F|, for each form.
args: seed body length out [form,form,...]"""
import sys, json, time, numpy as np
from bf import *

BOD = dict(square=(np.pi / 2 * np.arange(4), np.array([1.1, 1.1, 1.1, 1.1])),
           tri=(np.array([0.1, 2.3, 4.4]), np.array([0.5, 0.5, 0.5])),
           plate=(np.pi / 2 * np.arange(4), np.array([1.4, 0.17, 1.4, 0.17])),
           wedge=(np.array([np.pi / 2 - 0.4, -np.pi / 2 + 0.4, np.pi]), np.array([0.25, 0.25, 0.5])))


def corners(ang, off):
    o = np.argsort(np.mod(ang, 2 * np.pi)); ang, off = ang[o], off[o]
    n = np.stack([np.cos(ang), np.sin(ang)], 1)
    return np.array([np.linalg.solve(np.stack([n[k], n[(k + 1) % len(n)]]), [off[k], off[(k + 1) % len(n)]]) for k in range(len(n))])


def events(me, body, c0, dr, L):
    ang, off = body; n = np.stack([np.cos(ang), np.sin(ang)], 1); nd = n @ dr
    V = np.unique(np.concatenate([me.i0, me.i0 + np.array([2, 0]) * me.m[:, None], me.i0 + np.array([0, 2]) * me.m[:, None], me.i0 + 2 * me.m[:, None]]), axis=0)
    ev = []
    for ix, iy in V:
        f = -(n @ c0) - off + n @ np.array([ix * me.q, iy * me.q])       # f(s) = f - s nd <= 0
        lo, hi = -np.inf, np.inf
        for a, b in zip(f, nd):
            if b > 0: lo = max(lo, a / b)
            elif b < 0: hi = min(hi, a / b)
            elif a > 0: hi = -np.inf
        if lo < hi:
            for s, kd in ((lo, 'cover'), (hi, 'uncover')):
                if 0 < s < L: ev.append((s, kd, (int(ix), int(iy))))
    P = corners(ang, off)
    for f, (o, pos, st, LL, cm, cp, hang) in enumerate(me.faces):
        ax = 0 if o == 'v' else 1
        for r in P:
            if dr[ax] == 0: continue
            s = (pos * me.q - c0[ax] - r[ax]) / dr[ax]
            y = c0[1 - ax] + r[1 - ax] + s * dr[1 - ax] - st * me.q
            if 0 < s < L and 0 < y < LL: ev.append((s, 'tip', f))
    return sorted(ev, key=lambda e: e[0])


def state(p):
    return p.wet.copy(), [0 if d is None else len(d['bits']) for d in p.fd]


if __name__ == '__main__':
    seed, bname, L, out = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4]
    forms = sys.argv[5].split(',') if len(sys.argv) > 5 else ['none', 'A', 'B', 'Acell', 'Bcell', 'Ahull']
    mx = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 9
    rg = np.random.default_rng(seed)
    me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)])
    ang, off = BOD[bname]; body = (ang + rg.random() * 2 * np.pi, off * (0.9 + 0.2 * rg.random()))
    c0 = np.array([7.4, 6.4]) + rg.random(2); th = rg.random() * 2 * np.pi; dr = np.array([np.cos(th), np.sin(th)])
    ph = rg.random() * 2 * np.pi; U = np.array([np.cos(ph), np.sin(ph)])
    ev = events(me, body, c0, dr, L)
    Q = Quad(8); cache = {}; rec = []; t0 = time.time()
    print(seed, bname, 'events', len(ev), flush=True)
    for k, (s, kd, ob) in enumerate(ev[:mx]):
        gap = min([abs(s - e[0]) for j, e in enumerate(ev) if j != k] + [1.0])
        def F(x, form):
            S = Sys(Pose(me, [polybody(c0 + x * dr, *body)], 1.0, form), Q, cache); return S.drag(U)[0], S
        pm, pp = (Pose(me, [polybody(c0 + (s + d) * dr, *body)], 1.0, 'none') for d in (-1e-6, 1e-6))
        (wm, bm), (wp, bp) = state(pm), state(pp)
        r = dict(s=s, kind=kd, ob=ob, gap=gap, born=[int(n) for n in np.where(wp & ~wm)[0]], died=[int(n) for n in np.where(wm & ~wp)[0]],
                 bits=[(f, a, b, bool(me.faces[f][6])) for f, (a, b) in enumerate(zip(bm, bp)) if a != b])
        ch = r['born'] + r['died']
        r['hang'] = any(me.faces[f][6] for n in ch for f, _ in me.cf[n])
        for form in forms:
            for e in ((1e-9, 1e-6) if gap > 1e-5 else (1e-9,)):
                D = []
                for x in (e, 2 * e):
                    a, Sa = F(s + x, form); b, Sb = F(s - x, form); D.append(a - b)
                r[form + ('_9' if e == 1e-9 else '_6')] = float(np.linalg.norm(2 * D[0] - D[1]) / np.linalg.norm(a))
                r[form + '_nk'] = (Sb.nk, Sa.nk)
                if gap > 1e-5 and (r['born'] or r['died'] or r['bits']):          # the answer at rounding offsets, less the line through +-1e-9
                    P1, P2 = F(s + 1e-9, form)[0], F(s - 1e-9, form)[0]
                    if np.linalg.norm(P1 - P2) < 1e-7 * np.linalg.norm(P1):
                        r[form + '_flip'] = max(float(np.linalg.norm(F(s + x, form)[0] - (P1 + P2) / 2 - x / 2e-9 * (P1 - P2)) / np.linalg.norm(P1)) for x in (0.0, 1e-15, -1e-15, 1e-14, -1e-14, 1e-12, -1e-12))
        rec.append(r)
        print('%.4f %-7s hang %d born %s died %s bits %s ' % (s, kd, r['hang'], r['born'], r['died'], [(a, b) for _, a, b, _ in r['bits']])
              + ' '.join('%s %.1e/%.1e' % (f, r[f + '_9'], r.get(f + '_6', np.nan)) for f in forms), flush=True)
    json.dump(dict(seed=seed, body=bname, L=L, forms=forms, sec=time.time() - t0, rec=rec), open(out, 'w'))
