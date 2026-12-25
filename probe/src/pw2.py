"""2-D steady Stokes on an unfitted lattice, two fluid layers parted by a thin moving plate:
layer A: 0 < y < H(x) (film under the plate), layer B: H(x) + t < y < ytop (fluid behind the plate, lid at rest).
The plate moves rigidly with U. Lattice functions are shared by both layers (split=0) or owned by each layer (split=1).
Arms: P[:k[:m]] share lift and rows a piece; L[:k[:m]] cubic stream-function lift and rows; LS; B, B2 stream function."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, json, sys
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from pw import J, Geo, cumw, legs, step


def panels2(geo, h, ox, oy, t, ratio=1.25):
    Lx = geo.Lx
    xs = np.linspace(-Lx, Lx, 4001)
    Hs = geo.H(xs)
    br = [-Lx, Lx] + list(ox + h * np.arange(np.ceil((-Lx - ox) / h), np.floor((Lx - ox) / h) + 1))
    for off in ((0.,) if t is None else (0., t)):
        for j in range(int(np.floor((Hs.min() + off - oy) / h)), int(np.ceil((Hs.max() + off - oy) / h)) + 1):
            yj = oy + j * h - off
            f = Hs - yj
            for m in np.nonzero(f[:-1] * f[1:] < 0)[0]:
                br.append(brentq(lambda x: geo.H(x) - yj, xs[m], xs[m + 1], xtol=1e-15))
    br = np.unique(np.clip(np.array(br), -Lx, Lx))
    br = br[np.concatenate([[True], np.diff(br) > 1e-13])]
    out = []
    stack = [(a, b) for a, b in zip(br[:-1], br[1:])][::-1]
    tt = np.linspace(0, 1, 9)
    while stack:
        a, b = stack.pop()
        Hh = geo.H(a + (b - a) * tt)
        if Hh.max() > ratio * Hh.min():
            m = 0.5 * (a + b); stack.append((m, b)); stack.append((a, m))
        else:
            out.append((a, b))
    return np.array(out)


def run(g, h, arm, U=(0., -1.), ox=0.137, oy=-0.411, t=0.2, gb=2.57, lay='AB', split=0, rest=0, ngx=8, ngy=8, R=6., ratio=1.25, reg=1e-12):
    Ux, Uy = U
    geo = Geo(g, R=R)
    ytop = g + t + gb
    arm0 = arm
    parts = arm.split(':'); arm = parts[0]
    kdeg = int(parts[1]) if len(parts) > 1 else 1
    mdeg = int(parts[2]) if len(parts) > 2 else -1
    nsp = 3 if arm.endswith('2') else 4
    kind = {'P': 'P', 'L': 'L', 'LS': 'LS', 'B': 'B', 'B2': 'B'}[arm]
    mixed = kind != 'B'
    pairs = [(a_, b_) for a_ in range(kdeg + 1) for b_ in range(kdeg + 1 - a_)]
    bpairs = [(a_, b_) for a_ in range(mdeg + 1) for b_ in range(mdeg + 1 - a_) if a_ + b_ > 0]
    nr = len(pairs); nbub = len(bpairs); nloc = 9 + nbub
    pan = panels2(geo, h, ox, oy, t if 'B' in lay else None, ratio)
    tx, wx, Cx = cumw(ngx)
    ty, wy = leggauss(ngy)
    a, b = pan[:, 0], pan[:, 1]
    X = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * tx[None, :]
    WX = 0.5 * (b - a)[:, None] * wx[None, :]
    HX = geo.H(X)
    # film pressures of layer A (arm LS)
    q0 = Ux * HX - Uy * X
    dpL = -12 * q0 / HX ** 3 + 6 * Ux / HX ** 2
    dpS = -12 / HX ** 3
    def cum(d):
        tot = np.concatenate([[0.], np.cumsum((d * WX).sum(1))])[:-1]
        return tot[:, None] + 0.5 * (b - a)[:, None] * (d @ Cx.T)
    pL, pS = cum(dpL), cum(dpS)
    nL = np.abs(pL).max() if np.abs(pL).max() > 0 else 1.; nS = np.abs(pS).max()
    ci = np.floor((0.5 * (a + b) - ox) / h).astype(int)
    Hmid = geo.H(0.5 * (a + b))
    nb = 9 if mixed else nsp * nsp
    keys = {}
    def gidx(*k):
        if k not in keys: keys[k] = len(keys)
        return keys[k]
    nglob = 2 if kind == 'LS' else 0
    hasc = kind != 'P'
    acc = {L: dict(Ar=[], Ac=[], Av=[], fr=[], fv=[], fSr=[], fSv=[], eLL=0., eLS=0., eSS=0.) for L in lay}
    Br, Bc, Bv, rr, rv = [], [], [], [], []
    poff = 0
    bs = 4000
    for L in lay:
        A_ = acc[L]
        tagk = (L,) if split else ()
        if L == 'A':
            ylo_m = 0 * Hmid; yhi_m = Hmid; jlo = int(np.floor((0 - oy) / h)); jhi = int(np.floor((HX.max() - oy) / h))
        else:
            ylo_m = Hmid + t; yhi_m = ytop + 0 * Hmid; jlo = int(np.floor((HX.min() + t - oy) / h)); jhi = int(np.floor((ytop - oy) / h))
        ch_p, ch_j = [], []
        for j in range(jlo, jhi + 1):
            wet = np.nonzero((oy + j * h < yhi_m) & (oy + (j + 1) * h > ylo_m))[0]
            ch_p.append(wet); ch_j.append(np.full(len(wet), j))
        ch_p = np.concatenate(ch_p); ch_j = np.concatenate(ch_j); ch_i = ci[ch_p]
        o = np.lexsort((ch_p, ch_i, ch_j)); ch_p, ch_j, ch_i = ch_p[o], ch_j[o], ch_i[o]
        new = np.ones(len(ch_p), bool)
        new[1:] = ~((ch_j[1:] == ch_j[:-1]) & (ch_i[1:] == ch_i[:-1]) & (ch_p[1:] == ch_p[:-1] + 1))
        pl = np.cumsum(new) - 1
        npl = pl[-1] + 1
        if L == 'A':
            cylo = np.maximum(0., oy + ch_j * h); cyhi = np.minimum(HX[ch_p].max(1), oy + (ch_j + 1) * h)
        else:
            cylo = np.maximum(HX[ch_p].min(1) + t, oy + ch_j * h); cyhi = np.minimum(ytop, oy + (ch_j + 1) * h)
        bx0 = np.full(npl, 1e9); bx1 = np.full(npl, -1e9); by0 = np.full(npl, 1e9); by1 = np.full(npl, -1e9)
        np.minimum.at(bx0, pl, a[ch_p]); np.maximum.at(bx1, pl, b[ch_p]); np.minimum.at(by0, pl, cylo); np.maximum.at(by1, pl, cyhi)
        for s0 in range(0, len(ch_p), bs):
            sl = slice(s0, min(len(ch_p), s0 + bs)); n = sl.stop - sl.start
            p = ch_p[sl]; jj = ch_j[sl]; ii = ch_i[sl]; pc = pl[sl]
            x = np.repeat(X[p][:, :, None], ngy, 2)
            Hh = geo.H(x); H1 = geo.H(x, 1); H2 = geo.H(x, 2)
            if L == 'A':
                lo = np.maximum(0., oy + jj * h)[:, None, None] + 0 * Hh
                hi = np.minimum(Hh, (oy + (jj + 1) * h)[:, None, None])
            else:
                lo = np.maximum(Hh + t, (oy + jj * h)[:, None, None])
                hi = np.minimum(ytop, oy + (jj + 1) * h)[:, None, None] + 0 * Hh
            y = lo + (hi - lo) * 0.5 * (ty[None, None, :] + 1)
            wq = WX[p][:, :, None] * (hi - lo) * 0.5 * wy[None, None, :]
            x = x.reshape(n, -1); y = y.reshape(n, -1); wq = wq.reshape(n, -1)
            Hh = Hh.reshape(n, -1); H1 = H1.reshape(n, -1); H2 = H2.reshape(n, -1)
            z = 0 * x
            Hj = J(Hh, H1, z, H2, z, z); yj = J(y, z, 1 + z, z, z, z); xj = J(x, 1 + z, z, z, z, z)
            if L == 'A':
                eta = yj / Hj                         # 1 on the plate, 0 on the plane
                W = yj * (1 - eta)
                fw = Ux * Hj - Uy * xj; slope = Ux * Hj * (eta * eta * eta - eta * eta)
            else:
                Gj = (ytop - t) - Hj                  # gap of layer B
                d1 = ytop - yj
                eta = d1 / Gj                         # 1 on the plate, 0 on the lid
                W = d1 * (1 - eta)
                fw = Ux * (Hj + t) - Uy * xj; slope = -Ux * Gj * (eta * eta * eta - eta * eta)
                if rest: fw = 0 * fw; slope = 0 * slope      # the plate is at rest and the plane moves: layer A's energy is the same, layer B's true flow is zero
            if kind == 'P':
                uL = [J(eta.v * Ux, eta.x * Ux, eta.y * Ux), J(eta.v * Uy, eta.x * Uy, eta.y * Uy)]
                if rest and L == 'B': uL = [0 * uL[0], 0 * uL[1]]
                gL = np.stack([uL[0].x, uL[0].y, uL[1].x, uL[1].y], -1)
                gS = None
            else:
                S = step(eta, 'cub')
                psL = S * fw + slope
                gL = np.stack([psL.xy, psL.yy, -psL.xx, -psL.xy], -1)
                gS = np.stack([S.xy, S.yy, -S.xx, -S.xy], -1)
                A_['eLS'] += (wq * (gL * gS).sum(-1)).sum(); A_['eSS'] += (wq * (gS * gS).sum(-1)).sum()
            A_['eLL'] += (wq * (gL * gL).sum(-1)).sum()
            xi = (x - (ox + ii * h)[:, None]) / h; ze = (y - (oy + jj * h)[:, None]) / h
            if mixed:
                def q2(tq): return np.stack([(1 - tq) * (1 - 2 * tq), 4 * tq * (1 - tq), tq * (2 * tq - 1)], -1), np.stack([4 * tq - 3, 4 - 8 * tq, 4 * tq - 1], -1) / h
                Nx, dNx = q2(xi); Ny, dNy = q2(ze)
                N = (Nx[:, :, :, None] * Ny[:, :, None, :]).reshape(n, -1, 9)
                Ndx = (dNx[:, :, :, None] * Ny[:, :, None, :]).reshape(n, -1, 9)
                Ndy = (Nx[:, :, :, None] * dNy[:, :, None, :]).reshape(n, -1, 9)
                sx = 2 / (bx1[pc] - bx0[pc])[:, None]; sy = 2 / (by1[pc] - by0[pc])[:, None]
                sb = (x - 0.5 * (bx0[pc] + bx1[pc])[:, None]) * sx; tb = (y - 0.5 * (by0[pc] + by1[pc])[:, None]) * sy
                LV, LD = legs(sb, max(kdeg, mdeg, 1)); MV, MD = legs(tb, max(kdeg, mdeg, 1))
                if nbub:
                    be = 16 * xi * (1 - xi) * ze * (1 - ze); bex = 16 * (1 - 2 * xi) * ze * (1 - ze) / h; bey = 16 * xi * (1 - xi) * (1 - 2 * ze) / h
                    Mb = np.stack([LV[a_] * MV[b_] for a_, b_ in bpairs], -1)
                    Mbx = np.stack([LD[a_] * sx * MV[b_] for a_, b_ in bpairs], -1); Mby = np.stack([LV[a_] * MD[b_] * sy for a_, b_ in bpairs], -1)
                    N = np.concatenate([N, be[:, :, None] * Mb], -1)
                    Ndx = np.concatenate([Ndx, bex[:, :, None] * Mb + be[:, :, None] * Mbx], -1)
                    Ndy = np.concatenate([Ndy, bey[:, :, None] * Mb + be[:, :, None] * Mby], -1)
                px = W.v[:, :, None] * Ndx + W.x[:, :, None] * N
                py = W.v[:, :, None] * Ndy + W.y[:, :, None] * N
                K = np.einsum('nq,nqa,nqb->nab', wq, px, px) + np.einsum('nq,nqa,nqb->nab', wq, py, py)
                g_idx = np.array([[gidx(2 * i_ + aa, 2 * j_ + bb, *tagk) for aa in range(3) for bb in range(3)] + [gidx('b', L, p_, mm) for mm in range(nbub)]
                                  for i_, j_, p_ in zip(ii, jj, pc)])
                pds = (px, py)
                for d in range(2):
                    A_['Ar'].append(np.repeat(2 * g_idx + d, nloc, 1).ravel()); A_['Ac'].append(np.tile(2 * g_idx + d, (1, nloc)).ravel()); A_['Av'].append(K.ravel())
                    fl = np.einsum('nq,nqa->na', wq * gL[:, :, 2 * d], px) + np.einsum('nq,nqa->na', wq * gL[:, :, 2 * d + 1], py)
                    A_['fr'].append((2 * g_idx + d).ravel()); A_['fv'].append(fl.ravel())
                    if gS is not None:
                        fs = np.einsum('nq,nqa->na', wq * gS[:, :, 2 * d], px) + np.einsum('nq,nqa->na', wq * gS[:, :, 2 * d + 1], py)
                        A_['fSr'].append((2 * g_idx + d).ravel()); A_['fSv'].append(fs.ravel())
                qs = [LV[a_] * MV[b_] for a_, b_ in pairs]
                ridx = [nglob + nr * (poff + pc) + m for m in range(nr)]
                if nglob and L == 'A':
                    rp = lambda f: np.repeat(f[p][:, :, None], ngy, 2).reshape(n, -1)
                    qs += [rp(pL) / nL, rp(pS) / nS]; ridx += [np.full(n, 0), np.full(n, 1)]
                divL = gL[:, :, 0] + gL[:, :, 3]
                for qv, ri in zip(qs, ridx):
                    for d, pd in enumerate(pds):
                        bl = np.einsum('nq,nqa->na', wq * qv, pd)
                        Br.append(np.repeat(ri, nloc)); Bc.append((2 * g_idx + d).ravel()); Bv.append(bl.ravel())
                    rr.append(ri); rv.append(-(wq * qv * divL).sum(1))
            else:
                def b3(tq):
                    if nsp == 3:
                        return (np.stack([(1 - tq) ** 2, -2 * tq * tq + 2 * tq + 1, tq * tq], -1) / 2, np.stack([-2 * (1 - tq), -4 * tq + 2, 2 * tq], -1) / 2 / h,
                                np.stack([2 + 0 * tq, -4 + 0 * tq, 2 + 0 * tq], -1) / 2 / h ** 2)
                    v = np.stack([(1 - tq) ** 3, 3 * tq ** 3 - 6 * tq ** 2 + 4, -3 * tq ** 3 + 3 * tq ** 2 + 3 * tq + 1, tq ** 3], -1) / 6
                    d1_ = np.stack([-3 * (1 - tq) ** 2, 9 * tq ** 2 - 12 * tq, -9 * tq ** 2 + 6 * tq + 3, 3 * tq ** 2], -1) / 6 / h
                    d2_ = np.stack([6 * (1 - tq), 18 * tq - 12, -18 * tq + 6, 6 * tq], -1) / 6 / h ** 2
                    return v, d1_, d2_
                bx, bx1_, bx2_ = b3(xi); by, by1_, by2_ = b3(ze)
                T = lambda u, v: (u[:, :, :, None] * v[:, :, None, :]).reshape(n, -1, nb)
                Bj = J(T(bx, by), T(bx1_, by), T(bx, by1_), T(bx2_, by), T(bx1_, by1_), T(bx, by2_))
                P2 = W * W
                e = lambda f: f[:, :, None]
                Pj = J(e(P2.v), e(P2.x), e(P2.y), e(P2.xx), e(P2.xy), e(P2.yy))
                ph = Pj * Bj
                K = (np.einsum('nq,nqa,nqb->nab', wq, ph.xx, ph.xx) + 2 * np.einsum('nq,nqa,nqb->nab', wq, ph.xy, ph.xy)
                     + np.einsum('nq,nqa,nqb->nab', wq, ph.yy, ph.yy))
                g_idx = np.array([[gidx(i_ + aa, j_ + bb, *tagk) for aa in range(nsp) for bb in range(nsp)] for i_, j_ in zip(ii, jj)])
                A_['Ar'].append(np.repeat(g_idx, nb, 1).ravel()); A_['Ac'].append(np.tile(g_idx, (1, nb)).ravel()); A_['Av'].append(K.ravel())
                for ps_, r_, v_ in ((psL, 'fr', 'fv'), (S, 'fSr', 'fSv')):
                    fl = (np.einsum('nq,nqa->na', wq * ps_.xx, ph.xx) + 2 * np.einsum('nq,nqa->na', wq * ps_.xy, ph.xy)
                          + np.einsum('nq,nqa->na', wq * ps_.yy, ph.yy))
                    A_[r_].append(g_idx.ravel()); A_[v_].append(fl.ravel())
        poff += npl
    npiece = poff
    nl = (2 if mixed else 1) * len(keys)
    nc = len(lay) if hasc else 0
    nd = nl + nc
    Al, fl_, e0 = {}, {}, {}
    for k, L in enumerate(lay):
        A_ = acc[L]
        M = sp.coo_matrix((np.concatenate(A_['Av']), (np.concatenate(A_['Ar']), np.concatenate(A_['Ac']))), shape=(nd, nd)).tolil()
        f = np.bincount(np.concatenate(A_['fr']), np.concatenate(A_['fv']), nd)
        if hasc:
            fS = np.bincount(np.concatenate(A_['fSr']), np.concatenate(A_['fSv']), nd)
            M[nl + k, :nl] = fS[:nl]; M[:nl, nl + k] = fS[:nl][:, None]; M[nl + k, nl + k] = A_['eSS']; f[nl + k] = A_['eLS']
        Al[L] = M.tocsr(); fl_[L] = f; e0[L] = A_['eLL']
    A = sum(Al.values()); f = sum(fl_.values()); eLL = sum(e0.values())
    dg = A.diagonal()
    keep = dg > 0
    Dm = sp.diags(np.where(keep, 1 / np.sqrt(np.where(keep, dg, 1)), 0))
    idx = np.nonzero(keep)[0]
    As = (Dm @ A @ Dm).tocsr()[idx][:, idx]; fs_ = (Dm @ f)[idx]
    res = dict(arm=arm0, g=g, h=h, U=list(U), t=t, gb=gb, lay=lay, split=split, rest=rest, ox=ox, oy=oy, npiece=int(npiece), ndof=int(len(idx)))
    if not mixed:
        zs = spl.spsolve(As.tocsc(), -fs_)
        res.update(nrow=0)
    else:
        nrow = nglob + nr * npiece
        Bm = sp.coo_matrix((np.concatenate(Bv), (np.concatenate(Br), np.concatenate(Bc))), shape=(nrow, nd)).tocsr()
        rhs = np.bincount(np.concatenate(rr), np.concatenate(rv), nrow)
        Bs = (Bm @ Dm).tocsr()[:, idx]
        rn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
        kr = rn > 0
        Bd = (sp.diags(1 / rn[kr]) @ Bs[np.nonzero(kr)[0]]).toarray(); rhs = rhs[kr] / rn[kr]
        u, s, vt = np.linalg.svd(Bd, full_matrices=True)
        rk = int((s > 1e-9 * s[0]).sum()); Z = vt[rk:].T
        z0 = np.linalg.lstsq(Bd, rhs, rcond=1e-9)[0]
        Ad = As.toarray()
        zk = np.linalg.solve(Z.T @ Ad @ Z, -Z.T @ (fs_ + Ad @ z0)); zs = z0 + Z @ zk
        res.update(nrow=int(Bd.shape[0]), rank=rk, rowmis=float(np.abs(Bd @ zs - rhs).max()), smin=float(s[rk - 1] / s[0]))
    zf = np.zeros(nd); zf[idx] = Dm.diagonal()[idx] * zs
    res['D'] = float(eLL + 2 * f @ zf + zf @ (A @ zf))
    for L in lay:
        res['D' + L] = float(e0[L] + 2 * fl_[L] @ zf + zf @ (Al[L] @ zf))
    if hasc: res['c'] = [float(v) for v in zf[nl:]]
    return res


if __name__ == '__main__':
    out = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[2:])
    Ls = lambda k, d: kw.get(k, d).split(',')
    with open(out, 'a') as fo:
        for mot in Ls('mot', 'sq'):
            U = (0., -1.) if mot == 'sq' else (1., 0.)
            for g in Ls('g', '0.1'):
                for t in Ls('t', '0.2'):
                    for h in Ls('h', '1'):
                        for arm in Ls('arm', 'P'):
                            for sh in Ls('shift', '0'):
                                for lay, split in (('AB', 0), ('AB', 1)) if 'lay' not in kw else ((kw['lay'], int(kw.get('split', 0))),):
                                    s = float(sh)
                                    r = run(float(g), 1 / float(h), arm, U=U, ox=0.137 + 0.31 * s, oy=-0.411 + 0.27 * s, t=float(t), gb=float(kw.get('gb', 2.57)), lay=lay, split=split, rest=int(kw.get('rest', 0)))
                                    r['mot'] = mot; r['shift'] = s
                                    fo.write(json.dumps(r) + '\n'); fo.flush()
                                    print(arm, mot, 'g', g, 't', t, 'h 1/' + h, lay, split, 'rest', r['rest'], 'D %.8g' % r['D'], ' '.join('%s %.8g' % (k, r[k]) for k in ('DA', 'DB') if k in r), 'ndof', r['ndof'], 'nrow', r.get('nrow'), flush=True)
