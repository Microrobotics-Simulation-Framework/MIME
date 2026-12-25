"""arm.py OUTDIR MODE CASE...: one step's matrix, viscosity + alpha at the finest cell (density h^2 / (viscosity dt)) times mass.
modes: fix = moving walls given, several alpha, three solvers, then a second step started cold and warm; free = the body's six motions unknown;
warm = the old velocity put back in the rows before it starts the next step;
rows = the corrections put back twice, or once more after the block's own factor;
spec = ends of the cycle's spectrum and rough loads at alpha up to 1e8;
out = control, the finest level's patches left out."""
import json, resource, sys, time
from types import SimpleNamespace as NS
import numpy as np
import scipy.sparse as sp
import corr, ref
from disc import Disc
from geom import Rig
from graph import Graph, Failed
from gcases import rig as rig0
from levels import Solver
from loop import Sys, RAUG

nr = np.linalg.norm
ALPHA = (0.0, 1e-4, 1e-2, 1.0, 1e2, 1e4)


def rig(name):
    """a:I[:L] = own fresh poses, gaps 0.1, 0.03, 0.01 in turn, 3 and 5 levels in turn"""
    a = name.split(':')
    if a[0] == 'l':                                                 # l:I: line of centres along the lattice, the body's pole on a lattice plane
        r, i = np.random.default_rng(60213).random((30, 3)), int(a[1])
        d, gap = np.zeros(3), (0.03, 0.01, 0.1)[i % 3]
        d[i // 3 % 3] = 1
        off = r[i]
        off[i // 3 % 3] = gap
        return Rig(off, d, 4 - gap, 1.0, 3 + 2 * (i % 2), 3.0)
    if a[0] != 'a':
        return rig0(name)
    r = np.random.default_rng(90417)
    off, d = r.random((60, 3)), r.standard_normal((60, 3))
    d /= nr(d, axis=1)[:, None]
    i = int(a[1])
    return Rig(off[i], d[i], 4 - (0.1, 0.03, 0.01)[i % 3], 1.0, 3 + 2 * (i // 3 % 2), 3.0)


class Meas:
    """unknowns and energy rows by leaf level"""

    def __init__(s, dc, l):
        k = np.array([f.k for f in dc.leaves])
        s.ks = sorted(set(k.tolist()))
        s.row = np.repeat(k, np.diff(l.off))
        s.un = np.full(l.n, -99)
        for q, c in zip(k, l.cols):
            s.un[c] = np.maximum(s.un[c], q)
        d = np.zeros(l.n)
        for c, D in zip(l.cols, l.D):
            np.add.at(d, c, (D**2).sum(0))
        s.d = d

    def by(s, X):
        return np.array([nr(X[s.row == k], axis=0) for k in s.ks])

    def J(s, r, DU):
        """each level's residual over its diagonals, over that level's own energy"""
        q = np.array([nr((r / np.sqrt(s.d)[:, None])[s.un == k], axis=0) for k in s.ks])
        e = s.by(DU)
        return float((q / np.maximum(e, 1e-300)).max())


def cg(S, F, G, U, read, pj, mea, back=None, limit=45, stop=1e-10, want=None, rowsize=None, late=None):
    """the unchanged block loop; back: each correction put back in the rows before it is made conjugate"""
    sv, Q, DQ, H = S.sv, None, None, []
    S.norms(F, G)
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = pj(read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        if rowsize is not None:
            rows = float((nr(pj(S.B @ U) - G, axis=0) / rowsize(U)).max())
        h = dict(whole=w, scaled=sc, rows=rows, J=mea.J(rr, DU))
        if want is not None:
            dE = DU - want
            h['err'] = float((nr(dE, axis=0) / nr(want, axis=0)).max())
            h['errl'] = (mea.by(dE) / mea.by(want)).max(1).tolist()
        H.append(h)
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = sv.cycle(rr)
        if back is not None:
            Z = Z - back(pj(S.B @ Z))
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        DQ = q
        if late is not None:                                        # the rows once more, after the block has been divided by its own factor
            Q = Q - late(pj(S.B @ Q))
        U = U + Q @ (Q.T @ rr)
    return U, H


def first(H, f):
    return next((k for k, h in enumerate(H) if f(h)), None)


def brief(H, **k):
    s8, s10 = first(H, lambda h: h['whole'] < 1e-8), first(H, lambda h: h['whole'] < 1e-10)
    o = dict(steps8=s8, steps10=s10, stepsJ=first(H, lambda h: h['J'] < 1e-6), run=len(H) - 1, start_rows=H[0]['rows'], last=H[-1], hist={q: [h[q] for h in H] for q in ('whole', 'rows', 'J', 'err') if q in H[0]}, **k)
    if 'err' in H[0]:
        o['steps_true'] = first(H, lambda h: max(h['errl']) < 1e-6)
        if s8 is not None:
            o['at8'] = H[s8]
        if s10 is not None:
            o['at10'] = H[s10]
    return o


def energy(l):
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]))), (l.off[-1], l.n))
    D.eliminate_zeros()
    return D


def ends(S, g, seed=0, limit=60):
    """Lanczos ends of the cycle (corrected by the graph map, as in the loop) against the matrix on the kernel of the rows"""
    f = S.K((np.random.default_rng(10 + seed).standard_normal(S.l.n) / np.sqrt(S.sv.dc.diag))[:, None])
    x, d, al, be, r0, ro = np.zeros_like(f), None, [], [], None, None
    for k in range(limit):
        rr = f - S.K(x)
        rr = rr - S.BT @ g.pj(g.read(rr))
        z = S.sv.cycle(rr)
        z = z - g.T(g.pj(S.B @ z))
        rz = float((rr * z).sum())
        r0 = rz if r0 is None else r0
        if rz < 1e-18 * r0:
            break
        if d is not None:
            be.append(rz / ro)
        d = z if d is None else z + be[-1] * d
        al.append(rz / float((S.l.Dx(d)**2).sum()))
        x, ro = x + al[-1] * d, rz
    m = len(al)
    T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(m)])
    for i in range(m - 1):
        T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    e = np.linalg.eigvalsh(T)
    return dict(least=float(e[0]), top=float(e[-1]), low=e[:6].tolist(), steps=m)


def freed(dc, ratio):
    """the same system with the body's six motions as unknowns: energy columns = the lift's, rows B U - G v = 0, own mass = ratio x displaced x beta"""
    n, m = dc.n, 4 / 3 * np.pi * 27
    f = NS(rig=dc.rig, leaves=dc.leaves, kmin=dc.kmin, cell=dc.cell, gather=dc.gather, keys=dc.keys, m00=dc.m00, edges=dc.edges, n=n + 6, nb=6, one=dc.one, pj=dc.pj)
    b = np.arange(n, n + 6)
    f.cols = [np.concatenate([c, b]) for c in dc.cols]
    f.D = list(dc.full)
    if dc.beta:
        f.D[0] = np.concatenate([f.D[0], np.concatenate([np.zeros((6, f.D[0].shape[1] - 6)), np.diag(np.sqrt(dc.beta * ratio * m * np.array([1, 1, 1, .4, .4, .4])))], 1)])
    f.B = [np.concatenate([B, -dc.G[4 * i:4 * i + 4]], 1) for i, B in enumerate(dc.B)]
    f.Mb = dc.beta * ratio * m * np.diag([1, 1, 1, .4, .4, .4])
    return f


def pad(g, S, n):
    """the graph map for a system with extra unknowns the map does not touch"""
    T = lambda x: np.concatenate([g.T(x), np.zeros((S.l.n - n, x.shape[1]))])

    def read(f):
        p = g.Tt(f[:n])
        return p + g.Tt((f - S.BT @ p)[:n])
    return T, read


def main(out, mode, name):
    t0 = time.time()
    rec = dict(case=name, mode=mode, alpha={})
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), name, *a, flush=True)
    dc = Disc(rig(name))
    dc.assemble()
    L, n = dc.rig.L, dc.n
    rec.update(unknowns=n, leaves=len(dc.leaves), L=L, gap=float(4 - dc.rig.ecc))
    Dv, dv = dc.D, dc.diag
    A = {'fix': ALPHA, 'warm': (0.0, 1e-4, 1e-2, 1e4), 'spec': (0.0, 1.0, 1e2, 1e4, 1e6, 1e8)}.get(mode, (0.0, 1.0, 1e4))
    for al in A:
        beta = al * 4.0**L / dc.rig.h**2
        dc.system(beta)
        sv = Solver(dc, lambda *a: None)
        S = Sys(sv)
        mea = Meas(dc, S.l)
        o = rec['alpha']['%g' % al] = dict(beta=beta, arms={})
        g = Graph(dc, S.B)
        pj = g.pj
        F, G = dc.F, pj(dc.G)
        C = corr.Corr(energy(S.l), S.B, S.l)
        Y = ref.System(energy(S.l), S.B, F, G, dc.D0, dc.one)
        Ur, _, h = Y.refine(C, 25)
        Dr = Y.E(Ur).f()
        want = S.l.Dx(Ur.f())
        o['reference'] = dict(ru=h[-1]['ru'], rp=h[-1]['rp'], change=h[-1]['dE'], D=Dr.tolist())

        def run(key, F, G, U0, read, back, want, S=S, mea=mea, pj=pj, **k):
            try:
                U, H = cg(S, F, G, U0, read, pj, mea, back, want=want, **k)
            except (np.linalg.LinAlgError, ValueError) as x:
                o['arms'][key] = dict(broke=str(x))
                log('alpha %g' % al, key, 'BROKE', x)
                return None
            r = o['arms'][key] = brief(H, start_distance=H[0]['err'])
            if key in ('tree', 'graph', 'visc', 'twice', 'late'):
                E = -F.T @ U
                DU = S.l.Dx(U)
                r['drag_error'] = float(nr(dc.D0 + E + E.T + DU.T @ DU - Dr) / nr(Dr))
            log('alpha %g' % al, key, 'steps', r['steps8'], r['steps10'], 'true', r['steps_true'], 'J', r['stepsJ'], 'rows %.0e %.0e' % (H[0]['rows'], H[-1]['rows']), 'err %.0e' % H[-1]['err'], 'dist %.1e' % H[0]['err'])
            return U
        if mode in ('fix', 'free'):
            run('tree', F, G, sv.start(G), sv.treeT, None, want)
            U1 = run('graph', F, G, g.start(G), g.read, g.T, want)
        if mode == 'spec':
            run('graph', F, G, g.start(G), g.read, g.T, want)
            r = np.random.default_rng(4).standard_normal((n, 6)) / np.sqrt(dc.diag)[:, None]
            r = r - g.start(S.B @ r)
            run('rough', S.K(r), np.zeros_like(G) + 0.0, np.zeros_like(r), g.read, g.T, S.l.Dx(r), rowsize=lambda U: 1.0)
            o['ends'] = ends(S, g)
            log('alpha %g' % al, 'ends', '%.4f %.4f' % (o['ends']['least'], o['ends']['top']), np.round(o['ends']['low'], 4).tolist())
        if mode == 'rows':
            tw = lambda x: (lambda a: a + g.T(x - S.B @ a))(g.T(x))
            r = np.random.default_rng(4).standard_normal((n, 6)) / np.sqrt(dc.diag)[:, None]
            r = r - g.start(S.B @ r)
            u = S.l.Dx(r)
            Fr, z = S.K(r), np.zeros_like(G)
            for key, k in (('graph', {}), ('twice', dict(back=tw)), ('late', dict(late=g.T))):
                b = k.pop('back', g.T)
                run(key, F, G, g.start(G), g.read, b, want, **k)
                run(key + ' rough', Fr, z, 0 * r, g.read, b, u, rowsize=lambda U: nr(u, axis=0), **k)
        if mode in ('fix', 'warm'):
            if mode == 'warm':
                U1 = run('graph', F, G, g.start(G), g.read, g.T, want)
            if al:
                gv = Graph(NS(leaves=dc.leaves, cell=dc.cell, n=n, cols=dc.cols, D=Dv, diag=dv, B=dc.B, m00=dc.m00, edges=dc.edges), S.B)
                run('visc', F, G, gv.start(G), gv.read, gv.T, want)
                # the next step: old velocity = this one's; from the graph start and from the old velocity itself
                F2 = F.copy()
                for c, M in zip(dc.cols, dc.RM):
                    F2[c] += beta * M[:, :-6].T @ (M[:, :-6] @ U1[c] + M[:, -6:])
                Y2 = ref.System(energy(S.l), S.B, F2, G, dc.D0, dc.one)
                W2, _, h = Y2.refine(C, 25)
                o['reference2'] = dict(ru=h[-1]['ru'], rp=h[-1]['rp'], change=h[-1]['dE'])
                w2 = S.l.Dx(W2.f())
                run('cold2', F2, G, g.start(G), g.read, g.T, w2)
                run('warm2', F2, G, U1, g.read, g.T, w2)
                if mode == 'warm':
                    run('warm2 met', F2, G, U1 + g.T(G - pj(S.B @ U1)), g.read, g.T, w2)
                run('treewarm2', F2, G, U1, sv.treeT, None, w2)
        if mode == 'free':
            one = np.ones((6, 1)) * np.array([1, -.7, .4, .3, .8, -.5])[:, None]
            run('graph one load', F @ one, G @ one, g.start(G @ one), g.read, g.T, want @ one)
            for q in ((0.1, 1.0, 10.0) if al else (0.0,)):
                f = freed(dc, q)
                sf = Solver(f, lambda *a: None)
                Sf = Sys(sf)
                mf = Meas(dc, Sf.l)
                T, read = pad(g, Sf, n)
                v = np.linalg.inv(Dr + f.Mb)
                X = np.concatenate([Ur.f() @ v, v])
                Ff = np.concatenate([np.zeros((n, 6)), np.eye(6)])
                wf = Sf.l.Dx(X)
                o['free check %g' % q] = float(nr(Sf.K(X) + Sf.BT @ pj(read(Ff - Sf.K(X))) - Ff) / nr(Ff))
                Z = np.zeros((n + 6, 6))
                rs = lambda U: nr(G @ U[n:], axis=0) + (nr(G @ v, axis=0) if not U[n:].any() else 0)
                for key, rd, bk in (('tree', sf.treeT, None), ('graph', read, T)):
                    U = run('free %g %s' % (q, key), Ff, np.zeros((len(G), 6)), Z, rd, bk, wf, S=Sf, mea=mf, rowsize=rs)
                    if U is not None:
                        o['arms']['free %g %s' % (q, key)]['velocity_error'] = float(nr(U[n:] - v) / nr(v))
                run('free %g graph one load' % q, Ff @ one, np.zeros((len(G), 1)), Z[:, :1], read, T, wf @ one, S=Sf, mea=mf, rowsize=rs if False else (lambda U: nr(G @ (U[n:] if U[n:].any() else v @ one), axis=0)))
        if mode == 'out':
            sv.patch[0] = []
            run('left out', F, G, g.start(G), g.read, g.T, want)
        C.free()
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with open('%s/%s_%s.json' % (out, mode, name.replace(':', '_')), 'w') as fh:
            json.dump(rec, fh, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('done', '%.1e' % rec['peak'])


if __name__ == '__main__':
    bad = 0
    for c in sys.argv[3:]:
        try:
            main(sys.argv[1], sys.argv[2], c)
        except Exception:
            import traceback
            traceback.print_exc()
            bad = 1
    sys.exit(bad)
