"""python slope.py out.jsonl "form body gap param h place" / ..   slope of the drag along x of a rigid box: differences of the drag itself, and the drag's derivative at frozen coefficients"""
import sys, os
if os.environ.get("TIE"): sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tie"))        # second form with the one tie in its rule for points broken by a fixed margin
import json, time, traceback, math, numpy as np, scipy.sparse as sp, iface, cases, present, zpot_space as pot
def body(gap, par, s):
    """box over the floor of the turned room; par moved by s"""
    a, b, t, x, y = 1.6, .9, .12, 3., gap; d = dict(size=s) if par == 'size' else {}; a += d.get('size', 0); t += s if par == 'angle' else 0; x += s if par == 'along' else 0; y += s if par == 'away' else 0
    P = np.array([[-a/2, -b/2], [a/2, -b/2], [a/2, b/2], [-a/2, b/2]]); c, q = math.cos(t), math.sin(t); P = P@np.array([[c, q], [-q, c]]); lo = .8*math.sin(.12)+.45*math.cos(.12); return cases.pl(P+[x, y+lo])          # least gap = `gap` at s = 0
class Pr:
    def __init__(s, V, h, off):
        s.S = S = present.space(cases.scene(V=V), np.zeros((1, 3)), h, off); s.key = (S.N, S.B.shape[0], S.npc, len(S.W))
    def solve(s): S = s.S; R = S.resist(); s.D = float(R[0, 0]); s.u, s.p = S.u[:, 0], S.p[:, 0]; return s
    def frozen(s, o):
        """the functional of this geometry at the answer o of another one"""
        S = s.S; return float(o.u@(S.A@o.u)+2*o.p@(S.B@o.u)-o.p@(S.C@o.p))
    def same(s, o): return s.key[:3] == o.key[:3]
class Zp:
    def __init__(s, V, h, off):
        sc = cases.scene(V=V); s.sp = pot.Space(sc, pot.bits(sc)[0], iface.placed(sc, np.zeros((1, 3))), h, off); s.key = (tuple(s.sp.cell), s.sp.np)
    def solve(s): A = s.sp.level(); U = np.array([[1.], [0], [0]]); x = pot.direct(A, U); n = A.nc*A.nt; s.raw = np.einsum('zij,zj->zi', A.B, x[:n, 0].reshape(A.nc, -1)); s.num = x[n:, 0]/A.dz; s.ix = {c: k for k, c in enumerate(s.sp.cell)}; s.D = float(A.pair(x, U)[1][0]); return s
    def frozen(s, o): c = s.sp.cell; f = [np.r_[np.concatenate([o.raw[o.ix[c[z]]] for z in q]), o.num, 1., 0, 0] for _, _, q, _ in s.sp.box]; return float(sum(((R@v)**2).sum() for (_, _, _, R), v in zip(s.sp.box, f)))
    def same(s, o): return set(s.key[0]) == set(o.key[0])
F = dict(P=Pr, Z=Zp)
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for l in ' '.join(sys.argv[2:]).split('/'):
        f, gap, par, h, s0, *q = l.split(); q = int(q[0]) if q else 0; present.NG = q or 9; pot.OPT.update(nq=q or 10, nqo=q or 7, nlow=q or 6); gap, h, s0 = float(gap), float(h), float(s0); t = time.time(); r = dict(form=f, gap=gap, par=par, h=h, s0=s0, q=q); K = F[f]; off = (.13, .27); G = lambda s: K(body(gap, par, s), h, off)
        try:
            z = G(s0).solve(); r['D'] = z.D; r['fd'] = {}; r['frozen'] = {}; r['same'] = {}; r['points'] = {}
            for d in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                a, b = G(s0-d), G(s0+d); k = '%g' % d; r['same'][k] = [bool(a.same(z)), bool(b.same(z))]; r['points'][k] = [a.key[-1], z.key[-1], b.key[-1]]
                if a.same(z) and b.same(z): r['frozen'][k] = (b.frozen(z)-a.frozen(z))/2/d
                a.solve(); b.solve(); r['fd'][k] = (b.D-a.D)/2/d; r.setdefault('ends', {})[k] = [a.D, b.D]
        except Exception: r['bad'] = traceback.format_exc()[-700:]
        r['sec'] = round(time.time()-t); print(json.dumps(r), flush=True); fo.write(json.dumps(r)+'\n'); fo.flush()
