"""sep.py OUT.jsonl [key=value] CASE ...: at a stopped solve, the parts of the error with every product in double-double.
keys: tf (0 as posed, 1 x mirrored, 2 x and y swapped), more (steps past the stop), pert (1: stored numbers moved by a last digit), loop (0: reference only)"""
import json, sys, time, traceback
import numpy as np
import scipy.sparse as sp
import levels, maps, corr
from dd import DD, mv, tm
from disc import Disc
from gcases import rig
from geom import Rig
from levels import Solver
from parts import Sys3
from run3 import loads
nr = np.linalg.norm
EPS = 2.0**-53


def aligned(i, eps, tilt, gap):
    """the inner sphere's pole at the film on a lattice plane (eps off it), the line of centres along a lattice axis (tilt off it)"""
    g = np.random.default_rng(907 + i)
    off, a = g.random(3), i % 3
    d = np.zeros(3)
    d[a], d[(a + 1) % 3], d[(a + 2) % 3] = 1.0, tilt, -0.6 * tilt
    d /= nr(d)
    off[a] += np.round(off[a] + 7 - gap) + eps - (off[a] + (7 - gap) * d[a])
    return Rig(off, d, 4 - gap, 1.0, 3, 3.0)


def case(name):
    if '@' in name:                                                 # shifted.json: a pose moved to give its corner piece a chosen size
        return Rig(*json.load(open('shifted.json'))[name])
    a = name.split(':')
    if a[0] == 'al':
        return aligned(int(a[1]), float(a[2]), float(a[3]), float(a[4]) if len(a) > 4 else 0.03)
    if a[0] == 'l':                                                 # the lattice-aligned poses of seats/amass/arm.py, the same numbers
        r, i = np.random.default_rng(60213).random((30, 3)), int(a[1])
        d, gap = np.zeros(3), (0.03, 0.01, 0.1)[i % 3]
        d[i // 3 % 3] = 1
        off = r[i]
        off[i // 3 % 3] = gap
        return Rig(off, d, 4 - gap, 1.0, 3 + 2 * (i % 2), 3.0)
    return rig(name)


def moved(r, tf):
    if not tf:
        return r
    off, d = r.off.copy(), r.d.copy()
    if tf == 1:
        off[0], d[0] = -off[0], -d[0]
    else:
        off[[0, 1]], d[[0, 1]] = off[[1, 0]], d[[1, 0]]
    return Rig(off, d, r.ecc, r.h, r.L, r.m)


def back6(D, tf):
    """the drag of the moved pose in the first pose's motions"""
    if not tf:
        return D
    if tf == 1:
        s = np.array([-1., 1, 1, 1, -1, -1])
        return D * s[:, None] * s
    p, s = [1, 0, 2, 4, 3, 5], np.array([1., 1, 1, -1, -1, -1])
    return (D * s[:, None] * s)[p][:, p]


class St:
    """the stored system and its double-double reads"""

    def __init__(s, A, F, Bm, cut, f, psi, gm, D0):
        s.A, s.AT, s.F, s.FT, s.Bm, s.BmT = A, A.T.tocsr(), F, F.T.tocsr(), Bm, Bm.T.tocsr()
        s.Z, s.ZT, s.q, s.f, s.psi, s.gm, s.D0 = cut.Z, cut.ZT, cut.q, f, psi, gm, D0

    def solve(s, C, rounds=30):
        U, t, pm = DD(np.zeros_like(s.f)), DD(np.zeros((len(s.q), s.f.shape[1]))), DD(np.zeros_like(s.gm))
        nt, h = len(s.q), []
        for it in range(rounds):
            r = DD(s.f) - mv(s.AT, mv(s.A, U)) - mv(s.FT, mv(s.ZT, t)) - mv(s.BmT, pm)
            c = mv(s.Z, DD(s.psi) - mv(s.F, U))
            g = DD(s.gm) - mv(s.Bm, U)
            du, dp = C(r.f(), np.concatenate([s.q[:, None] * c.f(), g.f()]))
            U, t, pm = U + DD(du), t + DD(s.q[:, None] * dp[:nt]), pm + DD(dp[nt:])
            h.append(float((nr(s.A @ du, axis=0) / nr(s.A @ U.f(), axis=0)).max()))
            if not np.isfinite(h[-1]) or it > 3 and (h[-1] < 1e-18 or it > 10 and min(h[-5:]) > .3 * min(h[:-5])):
                break
        return U, h

    def drag(s, U):
        V = mv(s.A, U)
        c = tm(s.f, U)
        return (DD(s.D0) - c - c.T) + tm(V, V), V

    def rows(s, U, e):
        c = mv(s.Z, DD(s.psi) - mv(s.F, U)).f()
        g = (DD(s.gm) - mv(s.Bm, U)).f()
        return float((abs(s.q[:, None] * c).max(0) / e).max()), float((abs(g).max(0) / e).max())


def rel6(D, Dr):
    d = np.sqrt(np.abs(np.diag(Dr)))
    return float((abs(D - Dr) / d[:, None] / d).max())


def loop(sy, sv, mp, f, psi, gm, ref, more, stop=1e-9, limit=45, U0=None, f0=None):
    """run3.cgb, unchanged in its arithmetic; keeps U at the stop and goes on for `more` steps"""
    g = mp.data(psi)
    U = mp.meet(g, gm)
    V0 = 0.0
    if U0 is not None:                                              # the difference from the start is the unknown: its data are zero
        V0, U = sy.A @ U0, np.zeros_like(U)
        f = f0
    Q = DQ = None
    H, end, Us = [], None, None
    for k in range(limit + more + 1):
        DU = sy.A @ U
        rr = mp.rest(f - sy.AT @ DU)
        DU = DU + V0
        e = np.maximum(nr(DU, axis=0), 1e-300)
        Z = mp.back(sv.cycle(rr))
        t = (rr * Z).sum(0)
        h = dict(est=float((np.sqrt(np.abs(t)) / e).max()), neg=bool((t < 0).any()), res=float((nr(np.sqrt(sy.di)[:, None] * rr, axis=0) / e).max()), err=float((nr(DU - ref, axis=0) / nr(ref, axis=0)).max()))
        H.append(h)
        if end is None and (h['est'] < stop and not h['neg']):
            end, Us = k, U.copy()
        if not np.isfinite(h['est']) or k == limit + more or end is None and k == limit or end is not None and k >= end + more:
            break
        DZ = sy.A @ Z
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z, DZ = Z - Q @ a, DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q, DQ = np.linalg.solve(r.T, (Z / s).T).T, q
        h['cond'] = float(np.linalg.cond(r))
        h['qmax'] = float(abs(Q * np.sqrt(sy.diag)[:, None]).max())
        U = U + Q @ (Q.T @ rr)
    return Us, U, H, end


def where(sy, dc, E, top=3):
    """E: the error in energy rows. Its share by leaf"""
    row = np.repeat(np.arange(sy.nl), [len(D) for D in sy.D])
    by = np.bincount(row, (E**2).sum(1), sy.nl)
    wet = np.array([l.vol / l.h**3 for l in dc.leaves])
    o = np.argsort(-by)[:top]
    out = []
    for i in o:
        x = np.linalg.svd(sy.D[i] * np.sqrt(sy.di[sy.cols[i]]), compute_uv=False)
        x = x[x > 1e-14 * x[0]]
        out.append(dict(share=float(by[i] / by.sum()), wet=float(wet[i]), level=int(dc.leaves[i].k), least_sv2=float((x[-1] / x[0])**2), nfun=int(len(sy.cols[i])), rank=int(len(x))))
    cum = np.cumsum(np.sort(by)[::-1]) / by.sum()
    return dict(top=out, leaves90=int(np.searchsorted(cum, 0.9) + 1), share_wet_1e3=float(by[wet < 1e-3].sum() / by.sum()), share_wet_1e6=float(by[wet < 1e-6].sum() / by.sum()))


def measures(st, sy, dc, U, Vr, Dr, tag):
    """U in doubles. Everything against the double-double reference Vr = A U_dd, Dr its drag"""
    Ud = U if isinstance(U, DD) else DD(U)
    U = Ud.f()
    D, V = st.drag(Ud)
    n = nr(Vr.f(), axis=0)
    Vd = sy.A @ U
    Dd = st.D0 - st.f.T @ U - U.T @ st.f + Vd.T @ Vd
    aU = abs(sy.A) @ abs(U)
    e = (V - Vr).f()
    o = dict(T=float((nr(e, axis=0) / n).max()), T_cols=(nr(e, axis=0) / n).tolist(), M=float((nr((DD(Vd) - V).f(), axis=0) / n).max()), read_frow=float((nr(Vd - Vr.f(), axis=0) / n).max()),
             kappa=float((nr(aU, axis=0) / n).max()), umax=float(abs(U * np.sqrt(sy.diag)[:, None]).max() / n.min()), drag=rel6(D.f(), Dr.f()) if True else None, drag_dd=rel6((D - Dr).f() + Dr.f(), Dr.f()),
             drag_form=rel6(Dd, D.f()), where=where(sy, dc, e))
    o['drag_dd'] = float((abs((D - Dr).f()) / np.sqrt(np.abs(np.outer(np.diag(Dr.f()), np.diag(Dr.f()))))).max())
    o['rows_cut'], o['rows_mom'] = st.rows(Ud, n)
    if getattr(st, 'Bfull', None) is not None:                       # the other loop's reading: all rows as stored by leaf, over the data's norm, in doubles
        o['rows_leaf'] = float((nr(st.pj(st.Bfull @ U) - st.G, axis=0) / nr(st.G, axis=0)).max())
        from dd import Proj
        gn = nr(st.G, axis=0)
        o['rows_leaf_dd'] = float((nr(Proj(st.one)(mv(st.Bfull, Ud) - DD(st.G)).f(), axis=0) / gn).max())       # the same rows, product and projection in double-double
        o['kappa_B'] = float((nr(abs(st.Bfull) @ abs(U), axis=0) / gn).max())                                   # digits the double product B U can lose
        o['rows_leaf_form'] = float((nr((DD(st.Bfull @ U) - mv(st.Bfull, Ud)).f(), axis=0) / gn).max())           # rounding of the double product alone
        o['G_over_BU'] = float((gn / nr(st.Bfull @ U, axis=0)).min())
    print(tag, {k: ('%.2e' % v if isinstance(v, float) else v) for k, v in o.items() if k not in ('where', 'T_cols')}, 'where', o['where']['top'][0], o['where']['leaves90'], flush=True)
    return o


def main(out, name, tf=0, more=15, pert=1, loop_=1, rest='1e-8', arms='cut/tree', kcut='', fix='', mark='', vq=''):
    t0 = time.time()
    tf = int(tf)
    levels.REST = float(rest) if rest else None
    if kcut:
        levels.KCUT = float(kcut)
    if vq:                                                          # points a direction in the volume rule (4 as stored)
        import geom, disc
        geom.G4, geom.W4 = geom.gauss01(int(vq))
        disc.G4 = geom.G4
    dc = Disc(moved(case(name), tf))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    sy = Sys3(dc, sv)
    wet = np.array([l.vol / l.h**3 for l in dc.leaves])
    pt = [x for x in sv.stats if 'with_cut' in x]
    o = dict(case=name, tf=tf, rest=rest, kcut=kcut, fix=fix, vq=vq, cut_patches=[x['with_cut'] for x in pt], largest_cut=max(x['largest_cut'] for x in pt), smallest_kept=min(x['smallest_kept'] for x in pt), n=sy.n, leaves=sy.nl, smallest=float(wet.min()), wet_sorted=np.sort(wet)[:6].tolist())
    cut = maps.Map(sy, 'cut', maps.own_part(sy))
    f, psi, gm = loads(dc, sy, name, maps.Map.capacity(sy))['drag']
    st = St(sy.A, sy.F, sy.Bm, cut, f, psi, gm, dc.D0)
    st.Bfull, st.G, st.pj, st.one = sv.lv[0].G, dc.G, dc.pj, dc.one
    C = corr.Corr(sy.A, sp.vstack([sp.diags(cut.q) @ (cut.Z @ sy.F), sy.Bm]).tocsr(), sv.lv[0])
    Ur, h = st.solve(C)
    Dr, Vr = st.drag(Ur)
    n = nr(Vr.f(), axis=0)
    o['ref'] = dict(last=h[-1], rounds=len(h), rows=st.rows(Ur, n))
    o['D_hi'], o['D_lo'], o['D0'] = back6(Dr.h, tf).tolist(), back6(Dr.l, tf).tolist(), back6(dc.D0, tf).tolist()
    print(name, 'tf', tf, 'reference', o['ref'], 'drag diag', np.diag(Dr.f()), '%.0f s' % (time.time() - t0), flush=True)
    u = Ur.f()
    Vu = mv(sy.A, DD(u))
    o['R'] = float((nr((DD(sy.A @ u) - Vr).f(), axis=0) / n).max())                 # the error of FROW's reference vector
    o['R_round'] = float((nr((Vu - Vr).f(), axis=0) / n).max())                    # rounding U_dd to doubles
    o['R_prod'] = float((nr((DD(sy.A @ u) - Vu).f(), axis=0) / n).max())            # the double product
    o['kappa_ref'] = float((nr(abs(sy.A) @ abs(u), axis=0) / n).max())
    print(name, 'R %.2e round %.2e product %.2e kappa %.2e' % (o['R'], o['R_round'], o['R_prod'], o['kappa_ref']), flush=True)
    if int(loop_):
        truth = sy.A @ u
        for a in arms.split('/'):
            mp = cut if a == 'cut' else maps.Map(sy, a, cut.Q)
            if fix == 'diff':
                U0 = mp.meet(mp.data(psi), gm)
                f0 = (DD(f) - mv(st.AT, mv(sy.A, DD(U0)))).f()
                Us, Ue, H, end = loop(sy, sv, mp, f, psi, gm, truth, int(more), U0=U0, f0=f0)
                Us, Ue = (None if Us is None else DD(U0) + DD(Us)), DD(U0) + DD(Ue)
            else:
                Us, Ue, H, end = loop(sy, sv, mp, f, psi, gm, truth, int(more))
            rec = o[a] = dict(stop=end, hist=[(x['est'], x['res'], x['err'], x.get('cond', 0), x.get('qmax', 0)) for x in H])
            if mark and Us is not None and a == 'cut':
                # the same residual at the stop, read in the norm of a cycle that cuts at `mark` instead of 1e-10
                old, levels.KCUT = levels.KCUT, float(mark)
                sv2 = Solver(dc, lambda *a: None)
                levels.KCUT = old
                DU = sy.A @ Us
                rr = mp.rest(f - sy.AT @ DU)
                e = nr(DU, axis=0)
                rec['est_stop'] = float((np.sqrt(np.abs((rr * mp.back(sv.cycle(rr))).sum(0))) / e).max())
                rec['est_mark'] = float((np.sqrt(np.abs((rr * mp.back(sv2.cycle(rr))).sum(0))) / e).max())
                print(name, 'est at the stop %.2e, in the full norm %.2e' % (rec['est_stop'], rec['est_mark']), flush=True)
                del sv2
            if Us is not None:
                rec['frow_err'] = H[end]['err']
                rec['at_stop'] = measures(st, sy, dc, Us, Vr, Dr, name + ' ' + a + ' stop %d' % end)
                rec['at_end'] = measures(st, sy, dc, Ue, Vr, Dr, name + ' ' + a + ' end')
            if a == 'cut' and Us is not None and not fix:
                # the best any double vector near U_dd does: is T a floor of the unknowns themselves?
                rec['rounded_ref'] = measures(st, sy, dc, u, Vr, Dr, name + ' rounded reference')
    if int(pert):
        r = np.random.default_rng(7)

        def mvd(M):
            M = M.copy()
            M.data = M.data * (1 + EPS * r.choice([-2.0, 2.0], len(M.data)))
            return M
        s2 = St(mvd(sy.A), mvd(sy.F), mvd(sy.Bm), cut, f * (1 + EPS * r.choice([-2.0, 2.0], f.shape)), psi * (1 + EPS * r.choice([-2.0, 2.0], psi.shape)), gm * (1 + EPS * r.choice([-2.0, 2.0], gm.shape)), dc.D0)
        C.Z = []
        U2, h2 = s2.solve(C)
        D2, V2 = s2.drag(U2)
        o['pert'] = dict(last=h2[-1], field=float((nr((V2 - Vr).f(), axis=0) / n).max()), drag=float((abs((D2 - Dr).f()) / np.sqrt(np.abs(np.outer(np.diag(Dr.f()), np.diag(Dr.f()))))).max()))
        print(name, 'last digit moved', o['pert'], flush=True)
    C.free()
    o['sec'] = time.time() - t0
    with open(out, 'a') as F:
        F.write(json.dumps(o, default=float) + '\n')


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[2:]:
        if '=' in a:
            k, v = a.split('=')
            kw['loop_' if k == 'loop' else k] = v
    for a in sys.argv[2:]:
        if '=' not in a:
            try:
                main(sys.argv[1], a, **kw)
            except Exception as x:
                traceback.print_exc()
                with open(sys.argv[1], 'a') as F:
                    F.write(json.dumps(dict(case=a, error=repr(x), **kw)) + '\n')
