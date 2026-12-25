"""jmap.py: the joined loop: start, multiplier read and put-back by a map with the mean rows kept a face part (maps.py), each use repeated on what it left until rounding; conjugate directions as in the unchanged loop.
Measures a step: the whole residual (same formula as the unchanged loop's), the rows, and three in the energy norm: residual through the cycle, scaled residual, what the rows still lack put back into them."""
import numpy as np, scipy.sparse as sp
import maps
nr = np.linalg.norm

def routed(sy, cap, g):
    """leaf data (raw flux balances) as flows along the forest of largest capacity"""
    pa, pe, dep, st = maps.forest(sy.ends, cap, sy.nl); g, y = g.copy(), np.zeros((sy.m, g.shape[1]))
    for i in np.argsort(-dep, kind='stable'):
        if pa[i] >= 0: y[pe[i]] = g[i] if sy.ends[pe[i], 0] == i else -g[i]; g[pa[i]] += g[i]
    return y, float(abs(g[pa < 0]).max()), int(len(np.unique(st)))

class JMap:
    """T: (flows a part, rows 1 to 3) -> unknowns; its transpose; both settled"""
    def __init__(s, sy, kind='tree', Q=None): s.sy = sy; s.mp = maps.Map(sy, kind, Q); s.sc = 1 / np.sqrt(s.mp.cap)[:, None]; s.uses = 0; s.most = 0; s.info = s.mp.info
    def size(s, g, gm):
        """what the rows lack: the flow through the cut of every forest part, not the flow of a part (that may differ)"""
        y = s.mp.Z @ g; return max(float(abs((s.sc if s.mp.kind == 'tree' else s.mp.q[:, None]) * y).max()), float(abs(gm).max()))
    def T(s, g, gm):
        """repeated on what is left as long as that falls to under half"""
        sy = s.sy; x = s.mp.T(g, gm); s.uses += 1; k = 1; last = np.inf
        while True:
            a, b = g - sy.F @ x, gm - sy.Bm @ x; e = s.size(a, b)
            if not e < .5 * last or e == 0: break
            x = x + s.mp.T(a, b); s.uses += 1; k += 1; last = e
        s.most = max(s.most, k); return x
    def back(s, z): return z - s.T(s.sy.F @ z, s.sy.Bm @ z)
    def read(s, r):
        """jumps a part, multiplier of rows 1 to 3, and r less their share"""
        sy = s.sy; t = np.zeros((sy.m, r.shape[1])); pm = np.zeros((len(sy.rm), r.shape[1])); last = np.inf
        while True:
            q = s.mp.QT @ r; r1 = r - sy.BmT @ q; j = s.mp.vt(r1); s.uses += 1; e = max(float(abs(j / s.sc).max()), float(abs(q).max()))
            if not e < .5 * last: break
            t, pm, r, last = t + j, pm + q, r1 - sy.FT @ j, e
        return t, pm, r
    def bytes(s):
        z = lambda M: int(12 * M.nnz); mp = s.mp; o = dict(Q=z(mp.Q), F=z(s.sy.F))
        if mp.kind == 'tree': o.update(C=z(mp.C), Z=int(5 * mp.Z.nnz))
        else: o.update(Z=z(mp.Z), factor=int(8 * mp.info['fill']))
        return o
    def reads(s):
        """numbers read by one use (the map or its transpose, and the check of the rows beside it)"""
        mp = s.mp; k = mp.Q.nnz + s.sy.F.nnz + s.sy.Bm.nnz; return int(2 * k + (mp.C.nnz + mp.Z.nnz if mp.kind == 'tree' else mp.Z.nnz + 2 * mp.info['fill']))

def stop(h):
    """the energy stop: residual through the cycle, rows and scaled residual, all against the answer's own energy"""
    return bool(h['est'] < 1e-9 and not h['neg'] and h['lack'] < 1e-8 and h['res'] < 1e-7)

def loop(sy, jm, Dk, Dkt, cyc, F, psi, gm, D0, steps=60, ref=None, extra=6):
    """ends when both kinds of stop were met `extra` steps ago, at the limit, or when 14 steps bring nothing new"""
    B0 = (sp.diags(sy.m00) @ sy.W @ sy.F).tocsr(); B0T = B0.T.tocsr(); g0 = sy.m00[:, None] * (sy.W @ psi); Kf = F + 100. * (B0T @ g0 + sy.BmT @ gm); gn = np.sqrt((g0**2).sum(0) + (gm**2).sum(0)); fn = np.sqrt((Kf**2).sum(0) + gn**2); d = np.sqrt(sy.di)[:, None]
    U = jm.T(psi, gm); Q = DQ = None; H = []; k = 0
    while True:
        DU = Dk(U); KU = Dkt(DU); t, pm, rr = jm.read(F - KU); v = sy.F @ U - psi; vm = sy.Bm @ U - gm; w0 = sy.m00[:, None] * (sy.W @ v); q = rr - 100. * (B0T @ w0 + sy.BmT @ vm); w = np.sqrt((w0**2).sum(0) + (vm**2).sum(0))
        en = np.maximum(nr(DU, axis=0), 1e-300); Z = jm.back(cyc(rr)); s = (rr * Z).sum(0); lack = nr(Dk(jm.mp.T(-v, -vm)), axis=0); E = D0 - F.T @ U - U.T @ F + DU.T @ DU; c = t.T @ v + pm.T @ vm
        h = dict(whole=float((np.sqrt((q**2).sum(0) + w**2) / fn).max()), rows=float((w / np.where(gn > 0, gn, 1.)).max()), est=float((np.sqrt(abs(s)) / en).max()), neg=bool((s < 0).any()), res=float((nr(d * rr, axis=0) / en).max()), lack=float((lack / en).max()), E=((E + E.T) / 2).tolist(), M=((E + E.T) / 2 + c + c.T).tolist())
        if ref is not None: h['field'] = float((nr(DU - ref, axis=0) / np.maximum(nr(ref, axis=0), 1e-300)).max())
        H.append(h); b = [x['est'] for x in H]; a = next((i for i, x in enumerate(H) if x['whole'] < 1e-8), None); e = next((i for i, x in enumerate(H) if stop(x)), None)
        if k >= steps or not np.isfinite(b[-1]) or (a is not None and e is not None and k >= max(a, e) + extra) or k - int(np.argmin(b)) >= 14: break
        DZ = Dk(Z)
        if Q is not None:
            for _ in range(2): a = DQ.T @ DZ; Z, DZ = Z - Q @ a, DZ - DQ @ a
        s = nr(DZ, axis=0); s[s == 0] = 1.; DQ, r = np.linalg.qr(DZ / s); Q = np.linalg.solve(r.T, (Z / s).T).T; U = U + Q @ (Q.T @ rr); k += 1
    return U, H
