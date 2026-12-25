"""2-D steady Stokes between two facing circular walls on an unfitted lattice: pressure-driven flow through the gap.
python film2.py OUT key=value ... (lists by commas; every combination is run)"""
import numpy as np, json, sys
from numpy.polynomial.legendre import leggauss

R = 6.0; LX = 3.0


def bf(x, g):
    """half gap and two derivatives"""
    s = np.sqrt(R * R - x * x)
    return g / 2 + R - s, x / s, R * R / s ** 3


def panels(g, h, ox, oy, extra, centres, ratio=1.25, wmin=1e-9):
    br = [-LX, LX, 0.0] + list(extra) + list(centres)
    br += list(ox + h * np.arange(np.ceil((-LX - ox) / h), np.floor((LX - ox) / h) + 1))
    bmax = bf(LX, g)[0]
    for j in range(int(np.floor((-bmax - oy) / h)), int(np.ceil((bmax - oy) / h)) + 1):
        yy = abs(oy + j * h); t = R + g / 2 - yy
        if yy > g / 2 and 0 < t < R:
            xx = np.sqrt(R * R - t * t)
            if xx < LX: br += [xx, -xx]
    br = np.unique(np.clip(br, -LX, LX)); br = br[np.concatenate([[True], np.diff(br) > 1e-14])]
    out = []; stack = list(zip(br[:-1], br[1:]))[::-1]
    while stack:
        a, b = stack.pop(); bad = False
        for c in centres:
            v = bf(np.clip(np.array([a - c, b - c]), -LX, LX), g)[0]
            bad = bad or v.max() > ratio * v.min()
        if bad and (b - a) > wmin:
            m = 0.5 * (a + b); stack.append((m, b)); stack.append((a, m))
        else:
            out.append((a, b))
    return np.array(out)


def q2(t, h):
    return (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1),
            np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1) / h)


def run(g, h, arm, place=False, shift=0.0, ng=8, fo=0.37, oyf=0.41):
    """arms: P S I IF L LS LSx.  place: lattice line on the narrowest section."""
    ox = 0.0 if place else -fo * h
    oy = -oyf * h
    cut0 = arm in ('I', 'IF') or (arm == 'S' and g == 0)
    hasc = arm in ('L', 'LS', 'LSx') and g > 0
    hasrow = arm in ('LS', 'LSx') and g > 0
    rs = shift if arm == 'LSx' else 0.0
    tg, wg = leggauss(ng)
    # face functions on the section x = 0
    ffun = []; extra = []
    if arm == 'IF' and g > 0:
        b0 = g / 2
        for j in range(int(np.floor((-b0 - oy) / h)), int(np.floor((b0 - oy) / h)) + 1):
            lo = max(oy + j * h, -b0); hi = min(oy + (j + 1) * h, b0)
            if hi - lo > 0:
                y = lo + (hi - lo) * 0.5 * (tg + 1); w = (b0 * b0 - y * y) / (2 * b0); ww = (hi - lo) * 0.5 * wg
                l = (w @ ww) ** 2 / ((w * w) @ ww); ffun.append((j, l)); extra += list(np.linspace(-l / 2, l / 2, 9))
    pan = panels(g, h, ox, oy, extra, [0.0, rs] if rs else [0.0])
    a, b = pan[:, 0], pan[:, 1]; xm = 0.5 * (a + b); bm = bf(xm, g)[0]
    # film pressure of unit flux along x (shape only), from the throat the row is told
    def dps(x): return -12.0 / (2 * bf(np.clip(x - rs, -LX, LX), g)[0]) ** 3
    if hasrow:
        Xp = xm[:, None] + 0.5 * (b - a)[:, None] * tg[None, :]
        base = np.concatenate([[0.0], np.cumsum((dps(Xp) * 0.5 * (b - a)[:, None] * wg).sum(1))])
        ptot = base[-1]
    ci = np.floor((xm - ox) / h).astype(int)
    ch = []
    for p in range(len(pan)):
        for j in range(int(np.floor((-bm[p] - oy) / h)), int(np.floor((bm[p] - oy) / h)) + 1):
            if min(oy + (j + 1) * h, bm[p]) - max(oy + j * h, -bm[p]) > 0: ch.append((j, ci[p], p))
    ch.sort(); piece = []; k = -1
    for n_, (j, i, p) in enumerate(ch):
        if n_ == 0 or (j, i) != ch[n_ - 1][:2] or p != ch[n_ - 1][2] + 1 or (cut0 and a[p] == 0.0): k += 1
        piece.append(k)
    npiece = k + 1; keys = {}
    def idx(key):
        if key not in keys: keys[key] = len(keys)
        return keys[key]
    Kr, Kc, Kv, Br, Bc, Bv = [], [], [], [], [], []
    nrow = 3 * npiece + (1 if hasrow else 0)
    for (j, i, p), pc in zip(ch, piece):
        x = np.repeat(xm[p] + 0.5 * (b[p] - a[p]) * tg, ng); bb, b1, b2 = bf(x, g)
        yj = oy + j * h; lo = np.maximum(yj, -bb); hi = np.minimum(yj + h, bb); dy = np.maximum(hi - lo, 0.0)
        y = lo + dy * 0.5 * (np.tile(tg, ng) + 1); wq = np.repeat(0.5 * (b[p] - a[p]) * wg, ng) * dy * 0.5 * np.tile(wg, ng)
        w = bb / 2 - y * y / (2 * bb); wx = b1 / 2 + y * y * b1 / (2 * bb * bb); wy = -y / bb
        Nx, dNx = q2((x - (ox + i * h)) / h, h); Ny, dNy = q2((y - yj) / h, h)
        N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9)
        Ndx = (dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9); Ndy = (Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9)
        px = wx[:, None] * N + w[:, None] * Ndx; py = wy[:, None] * N + w[:, None] * Ndy; z = 0 * px
        G = [np.stack([px, py, z, z], 1), np.stack([z, z, px, py], 1)]
        dof = [idx(('n', 2 * i + aa, 2 * j + cc, d)) for d in range(2) for aa in range(3) for cc in range(3)]
        if hasc:
            H = 2 * bb; H1 = 2 * b1; H2 = 2 * b2; e = (y + bb) / H
            ey = 1 / H; ex = -b1 / H - e * H1 / H; exy = -H1 / H ** 2
            exx = -b2 / H + b1 * H1 / H ** 2 - ex * H1 / H - e * H2 / H + e * H1 ** 2 / H ** 2
            S1 = 6 * e - 6 * e * e; S2 = 6 - 12 * e
            pxx = S2 * ex * ex + S1 * exx; pxy = S2 * ex * ey + S1 * exy; pyy = S2 * ey * ey
            G.append(np.stack([pxy, pyy, -pxx, -pxy], 1)[:, :, None]); dof.append(idx(('c',)))
        for jf, l in ffun:
            if jf == j and a[p] >= -l / 2 - 1e-15 and b[p] <= l / 2 + 1e-15:
                s = (y - yj) / h; T = 4 * s * (1 - s); Tn = 1 - (2 * x / l) ** 2
                fx = (wx * Tn - w * 8 * x / l ** 2) * T; fy = (wy * T + w * 4 * (1 - 2 * s) / h) * Tn
                G.append(np.stack([fx, fy, 0 * fx, 0 * fx], 1)[:, :, None]); dof.append(idx(('f', jf)))
        G = np.concatenate(G, 2); dof = np.array(dof); nl = len(dof)
        K = np.einsum('q,qka,qkb->ab', wq, G, G); dv = G[:, 0] + G[:, 3]
        Kr.append(np.repeat(dof, nl)); Kc.append(np.tile(dof, nl)); Kv.append(K.ravel())
        qs = [1 + 0 * x, (x - (ox + (i + 0.5) * h)) / h, (y - (yj + 0.5 * h)) / h]; ri = [3 * pc, 3 * pc + 1, 3 * pc + 2]
        if hasrow:
            xk = xm[p] + 0.5 * (b[p] - a[p]) * tg
            inner = np.array([(dps(a[p] + (xx - a[p]) * 0.5 * (tg + 1)) * (xx - a[p]) * 0.5 * wg).sum() for xx in xk])
            qs.append(np.repeat(base[p] + inner - 0.5 * ptot, ng) / abs(ptot)); ri.append(3 * npiece)
        for qv, r in zip(qs, ri):
            Br.append(np.full(nl, r)); Bc.append(dof); Bv.append((wq * qv) @ dv)
    n = len(keys); K = np.zeros((n, n)); np.add.at(K, (np.concatenate(Kr), np.concatenate(Kc)), np.concatenate(Kv))
    B = np.zeros((nrow, n)); np.add.at(B, (np.concatenate(Br), np.concatenate(Bc)), np.concatenate(Bv))
    # load: half the flux through each end
    f = np.zeros(n)
    for xe, sg in ((-LX, 1e-9), (LX, -1e-9)):
        be = bf(xe, g)[0]; i = int(np.floor((xe + sg - ox) / h))
        for j in range(int(np.floor((-be - oy) / h)), int(np.floor((be - oy) / h)) + 1):
            yj = oy + j * h; lo = max(yj, -be); hi = min(yj + h, be)
            if hi <= lo: continue
            y = lo + (hi - lo) * 0.5 * (tg + 1); ww = (hi - lo) * 0.5 * wg; w = be / 2 - y * y / (2 * be)
            Nx = q2(np.array([(xe - (ox + i * h)) / h]), h)[0][0]; Ny = q2((y - yj) / h, h)[0]
            for aa in range(3):
                for cc in range(3):
                    key = ('n', 2 * i + aa, 2 * j + cc, 0)
                    if key in keys: f[keys[key]] += 0.5 * Nx[aa] * ((w * Ny[:, cc]) @ ww)
    if hasc: f[keys[('c',)]] = 1.0
    d = np.diag(K).copy(); keep = d > 0; s = 1 / np.sqrt(d[keep]); Ks = K[np.ix_(keep, keep)] * np.outer(s, s); fs = f[keep] * s
    Bs = B[:, keep] * s; rn = np.sqrt((Bs ** 2).sum(1)); Bs = Bs[rn > 0] / rn[rn > 0][:, None]
    U, sv, Vt = np.linalg.svd(Bs, full_matrices=True); rk = int((sv > 1e-10 * sv[0]).sum()); Z = Vt[rk:].T
    A = Z.T @ Ks @ Z; rhs = Z.T @ fs; ev = np.linalg.eigvalsh(A)
    yv = np.linalg.lstsq(A, rhs, rcond=1e-13)[0] if ev[0] < 1e-12 * ev[-1] else np.linalg.solve(A, rhs)
    zz = Z @ yv; C = float(fs @ zz)
    # thin-film value on the same panels
    Xq = xm[:, None] + 0.5 * (b - a)[:, None] * tg[None, :]
    rey = float((12.0 / (2 * bf(Xq, g)[0]) ** 3 * 0.5 * (b - a)[:, None] * wg).sum()) if g > 0 else float('inf')
    o = dict(arm=arm, g=g, h=h, place=int(place), shift=rs, C=C, Rrey=rey, ratio=(1 / C) / rey if C > 0 and g > 0 else None,
             n=int(keep.sum()), rows=int(len(Bs)), rank=rk, sv_keep=float(sv[rk - 1] / sv[0]),
             sv_drop=float(sv[rk] / sv[0]) if rk < len(sv) else 0.0, emin=float(ev[0]), emax=float(ev[-1]),
             npan=len(pan), npiece=int(npiece), diss=float(zz @ (Ks @ zz)), rowres=float(abs(Bs @ zz).max()))
    if hasc: o['c'] = float(zz[list(np.nonzero(keep)[0]).index(keys[('c',)])] * s[list(np.nonzero(keep)[0]).index(keys[('c',)])])
    if ffun: o['l'] = [float(l) for _, l in ffun]
    return o


if __name__ == '__main__':
    out = sys.argv[1]; kw = dict(x.split('=') for x in sys.argv[2:])
    L = lambda k, dflt: kw.get(k, dflt).split(',')
    with open(out, 'a') as fo_:
        for g in L('g', '0.1'):
            for h in L('h', '1'):
                for arm in L('arm', 'P'):
                    for pl in L('place', '0'):
                        try:
                            r = run(float(g), 1 / float(h), arm, place=pl == '1', shift=float(kw.get('shift', 0.05)),
                                    fo=float(kw.get('fo', 0.37)), oyf=float(kw.get('oyf', 0.41)))
                        except Exception as ex:
                            r = dict(arm=arm, g=float(g), h=1 / float(h), place=int(pl), error=repr(ex)[:200])
                        fo_.write(json.dumps(r) + '\n'); fo_.flush()
                        print(arm, 'g', g, 'h 1/' + h, 'place', pl, 'C %.6g' % r.get('C', -1), 'ratio', r.get('ratio'), 'c', r.get('c'),
                              'n', r.get('n'), 'rk', r.get('rank'), r.get('sv_keep'), r.get('sv_drop'), r.get('error', ''), flush=True)
