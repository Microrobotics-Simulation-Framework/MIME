"""every event on a straight path, at rest: force step J = 2 D(s) - D(2s) at s = 1e-9 (over |F|), slope jump, forms side by side; 'x/s' = form x with the split.
args: seed kind L out forms    kinds: square tri plate wedge (one body), pair (two bodies with a gap), wall (a thin wall with a free end beside a square)"""
import sys, json, time, numpy as np
from bf import *
from audit import BOD, corners


def scene(seed, kind):
    rg = np.random.default_rng(seed); me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)]); th, ph = rg.random(2) * 2 * np.pi
    c0 = np.array([7.0, 6.4]) + rg.random(2); dr = np.array([np.cos(th), np.sin(th)]); U = np.array([np.cos(ph), np.sin(ph)])
    if kind in BOD:
        a, o = BOD[kind]; B = [(a + rg.random() * 2 * np.pi, o * (0.9 + 0.2 * rg.random()), np.zeros(2))]
    else:
        r = rg.random() * 2 * np.pi; t, n = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)]); sq = np.pi / 2 * np.arange(4)
        if kind == 'pair':
            g = rg.uniform(0.15, 0.6); B = [(sq + r, np.array([1.0, 0.7, 1.0, 0.7]), -(0.7 + g / 2) * n + 0.2 * t), (sq + r + rg.uniform(-.1, .1), np.array([0.8, 0.7, 0.8, 0.7]), (0.75 + g / 2) * n)]
        else:
            w = 10 ** rg.uniform(-3, -0.7); B = [(sq + r, np.array([1.3, w, 1.3, w]), np.zeros(2)), (sq + r + 0.3, np.full(4, 0.5), -1.2 * n)]
    return me, B, c0, dr, U


def events(me, B, c0, dr, L):
    ev = []; V = np.unique(np.concatenate([me.i0 + np.array(d) * me.m[:, None] for d in ((0, 0), (2, 0), (0, 2), (2, 2))]), axis=0)
    for b, (ang, off, sh) in enumerate(B):
        n = np.stack([np.cos(ang), np.sin(ang)], 1); nd = n @ dr; c = c0 + sh
        for ix, iy in V:
            f = -(n @ c) - off + n @ np.array([ix * me.q, iy * me.q]); lo, hi = -np.inf, np.inf
            for a, d in zip(f, nd):
                if d > 0: lo = max(lo, a / d)
                elif d < 0: hi = min(hi, a / d)
                elif a > 0: hi = -np.inf
            if lo < hi:
                ev += [(s, k, (int(ix), int(iy)), b) for s, k in ((lo, 'cover'), (hi, 'uncover')) if 0 < s < L]
        for f, (o, pos, st, LL, cm, cp, hang) in enumerate(me.faces):
            ax = 0 if o == 'v' else 1
            for r in corners(ang, off):
                s = (pos * me.q - c[ax] - r[ax]) / dr[ax]; y = c[1 - ax] + r[1 - ax] + s * dr[1 - ax] - st * me.q
                if 0 < s < L and 0 < y < LL: ev.append((s, 'tip', f, b))
    return sorted(ev, key=lambda e: e[0])


def main(argv):
    seed, kind, L, out, forms = int(argv[0]), argv[1], float(argv[2]), argv[3], argv[4].split(',')
    me, B, c0, dr, U = scene(seed, kind); ev = events(me, B, c0, dr, L); Q = Quad(8); cache = {}; rec = []; t0 = time.time(); print(seed, kind, 'events', len(ev), flush=True)
    P = lambda x, fm: Pose(me, [polybody(c0 + sh + x * dr, a, o) for a, o, sh in B], 1.0, fm.split('/')[0], split='/' in fm)
    def F(x, fm):
        S = Sys(P(x, fm), Q, cache); return S.drag(U)[0], S
    for k, (s, kd, ob, b) in enumerate(ev):
        gap = min([abs(s - e[0]) for j, e in enumerate(ev) if j != k] + [1.0])
        if gap < 1e-7: continue
        pm, pp = P(s - 2e-9, 'none/s'), P(s + 2e-9, 'none/s'); nl = me.nl
        lw = lambda p: np.array([any(p.wet[e] for e in p.parts[n]) for n in range(nl)]); np_ = lambda p: [sum(bool(p.wet[e]) for e in p.parts[n]) for n in range(nl)]
        wm, wp = lw(pm), lw(pp); ba, bb = ([0 if d is None else len(d['bits']) for d in p.fd] for p in (pm, pp)); ka, kb = np_(pm), np_(pp)
        born, died = np.where(wp & ~wm)[0], np.where(wm & ~wp)[0]
        bits = [(a, c) for a, c in zip(ba, bb) if a != c]; parts = [(a, c) for n, (a, c) in enumerate(zip(ka, kb)) if a != c and a and c]
        cls = 'birth' if len(born) else 'death' if len(died) else 'bits' if any(a and c for a, c in bits) else 'face' if bits else kd
        r = dict(s=s, cls=cls, kd=kd, body=b, gap=gap, bits=bits, parts=parts, unk=[pm.nc, pp.nc], reg=[len(np.unique(p.region[p.wet])) for p in (pm, pp)],
                 hang=bool(any(me.faces[f][6] for n in list(born) + list(died) for f, _ in me.cf[n])))
        ref = None
        for fm in forms:
            D = []
            for x in (1e-9, 2e-9):
                a, Sa = F(s + x, fm); c, Sb = F(s - x, fm); D.append(a - c)
            r[fm] = float(np.linalg.norm(2 * D[0] - D[1]) / np.linalg.norm(a)); r[fm + '_nk'] = (Sb.nk, Sa.nk); r[fm + '_res'] = max(Sa.res, Sb.res)
            if gap > 1e-3:
                if ref is None: ref = np.linalg.norm(F(s + .03, 'none')[0] - F(s - .03, 'none')[0]) / 0.06
                r[fm + '_k'] = [float(np.linalg.norm(F(s + 2 * x, fm)[0] - F(s + x, fm)[0] - F(s - x, fm)[0] + F(s - 2 * x, fm)[0]) / x / ref) for x in (1e-4, 1e-5)]
        rec.append(r); json.dump(dict(seed=seed, kind=kind, forms=forms, rec=rec), open(out, 'w'))
        print('%.4f %-7s bits %s parts %s unk %s ' % (s, cls, bits, parts, r['unk']) + ' '.join('%s %.1e k %s' % (f, r[f], '/'.join('%.0e' % v for v in r.get(f + '_k', []))) for f in forms), '%.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
