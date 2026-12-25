"""python att3.py NAME OUT [mode]: loop with and without the correction put back in the rows, instrumented.
NAME: a case of xcases.json, pK_GAP, or fNN (fresh.json). mode: 'rt' also builds with the row cut lowered."""
import json, os, sys, time
import numpy as np
from geom import Rig, pose
from disc import Disc
import levels
from levels import Solver
from loop import Sys, direct

EPS = 2.0**-53
HERE = os.path.dirname(os.path.abspath(__file__))


def rig(name, h=1.0, L=3, m=3.0):
    if name[0] == 'p':
        q, g = name[1:].split('_')
        return Rig(*pose(int(q)), 4 - float(g), h, L, m)
    c = json.load(open(os.path.join(HERE, 'fresh.json' if name[0] == 'f' else 'xcases.json')))[name]
    return Rig(c['off'], c['d'], c['ecc'], h, L, m)


class Case:
    def __init__(s, name):
        s.dc = dc = Disc(rig(name))
        dc.assemble()
        s.sv = sv = Solver(dc, lambda *a: None)
        s.S = S = Sys(sv)
        S.norms(dc.F, dc.G)
        s.B, s.pj, s.l = S.B, S.pj, S.l
        s.gn = np.linalg.norm(dc.G, axis=0)
        s.aB = abs(s.B)

    def ref(s, Ud):
        s.DUd = s.l.Dx(Ud)
        s.nU = np.linalg.norm(s.DUd, axis=0)
        s.Ds = s.drag(Ud, s.DUd)

    def drag(s, U, DU):
        c = s.dc.F.T @ U
        return s.dc.D0 - c - c.T + DU.T @ DU

    def watch(s, U, p):
        DU = s.l.Dx(U)
        w, sc, rows = s.S.resid(U, p, s.l.Dty(DU))
        return dict(whole=w, scaled=sc, rows=rows, energy=float((np.linalg.norm(DU - s.DUd, axis=0) / s.nU).max()),
                    drag=float(np.linalg.norm(s.drag(U, DU) - s.Ds) / np.linalg.norm(s.Ds)),
                    rep=float((EPS * np.linalg.norm(s.aB @ abs(U), axis=0) / s.gn).max()))

    def fix(s, z, sign=-1.0):
        return z + sign * s.sv.tree(s.pj(s.B @ z))

    def loop(s, cyc, U=None, limit=45, stop=1e-10, lift=False):
        """block CG on the projected residual; true residual every step."""
        S, sv, F = s.S, s.sv, s.dc.F
        U = sv.start(s.dc.G) if U is None else U
        Q = DQ = None
        H = []
        for k in range(limit + 1):
            rr = F - S.K(U)
            p = S.pj(sv.treeT(rr))
            rr = rr - S.BT @ p
            H.append(s.watch(U, p))
            if H[-1]['whole'] < stop or k == limit:
                break
            Z = cyc(rr)
            DZ = s.l.Dx(Z)
            nz = np.linalg.norm(DZ, axis=0)
            bz = S.pj(S.B @ Z)
            H[-1]['roc'] = float((np.linalg.norm(bz, axis=0) / nz).max())
            if lift:
                H[-1]['lift'] = float((np.linalg.norm(s.l.Dx(sv.tree(bz)), axis=0) / nz).max())
            if Q is not None:
                for _ in range(2):
                    a = DQ.T @ DZ
                    Z, DZ = Z - Q @ a, DZ - DQ @ a
            sc = np.linalg.norm(DZ, axis=0)
            try:
                q, r = np.linalg.qr(DZ / sc)
                Q = np.linalg.solve(r.T, (Z / sc).T).T
            except np.linalg.LinAlgError:
                break
            DQ = q
            dU = Q @ (Q.T @ rr)
            if not np.isfinite(dU).all():
                break
            H[-1]['drow'] = float((np.linalg.norm(S.pj(S.B @ dU), axis=0) / s.gn).max())
            U = U + dU
        return U, H

    def lanczos(s, cyc, seed=3, limit=40):
        S, sv = s.S, s.sv
        zu = np.random.default_rng(10 + seed).standard_normal(s.l.n) / np.sqrt(sv.dc.diag)
        f = S.K(zu[:, None])
        x, d, al, be = np.zeros_like(f), None, [], []
        rz0 = rzo = None
        for k in range(limit):
            rr = f - S.K(x)
            rr = rr - S.BT @ S.pj(sv.treeT(rr))
            z = cyc(rr)
            rz = float((rr * z).sum())
            rz0 = rz if rz0 is None else rz0
            if not rz > 1e-14 * rz0:
                break
            if d is not None:
                be.append(rz / rzo)
                d = z + be[-1] * d
            else:
                d = z
            al.append(rz / float((s.l.Dx(d)**2).sum()))
            x = x + al[-1] * d
            rzo = rz
        n = len(al)
        be = be[:n - 1]
        T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)])
        for i in range(n - 1):
            T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
        e = np.linalg.eigvalsh(T)
        return dict(least=float(e[0]), top=float(e[-1]), steps=n, negative=bool(rz <= 0))

    def once(s):
        """numbers measured once: where the rows of a correction come from, how well the tree puts rows back, symmetry."""
        S, sv, F, pj, B = s.S, s.sv, s.dc.F, s.pj, s.B
        U0 = sv.start(s.dc.G)
        rr = F - S.K(U0)
        rr = (rr - S.BT @ pj(sv.treeT(rr)))[:, :1]
        o = {}
        z = sv.cycle(rr)
        d1 = pj(B @ z)
        c = 1.3712890625
        d2 = pj(B @ sv.cycle(c * rr)) / c
        o['nonlinear'] = float(np.linalg.norm(d2 - d1) / np.linalg.norm(d1))
        o['roc0'] = float(np.linalg.norm(d1) / np.linalg.norm(s.l.Dx(z)))
        t = sv.tree(d1)
        o['tree_left_on_loss'] = float(np.linalg.norm(pj(B @ t) - d1) / np.linalg.norm(d1))
        o['lift0'] = float(np.linalg.norm(s.l.Dx(t)) / np.linalg.norm(s.l.Dx(z)))
        g = pj(np.random.default_rng(5).standard_normal((B.shape[0], 1)) * np.abs(s.dc.G).max())
        t = sv.tree(g)
        o['tree_left_random'] = float(np.linalg.norm(pj(B @ t) - g) / np.linalg.norm(g))
        o['tree_norm_random'] = float(np.linalg.norm(s.l.Dx(t)) / np.linalg.norm(g))
        rng = np.random.default_rng(7)
        a, b = [x - S.BT @ pj(sv.treeT(x)) for x in (S.K(rng.standard_normal((s.l.n, 1)) / np.sqrt(sv.dc.diag)[:, None]) for _ in range(2))]
        for k, cy in (('base', sv.cycle), ('fix', lambda r: s.fix(sv.cycle(r)))):
            za, zb = cy(a), cy(b)
            ab, ba = float((b * za).sum()), float((a * zb).sum())
            o['asym_' + k] = abs(ab - ba) / np.sqrt(float((a * za).sum()) * float((b * zb).sum()))
        o['start_energy'] = float((np.linalg.norm(s.l.Dx(U0) - s.DUd, axis=0) / s.nU).max())
        return o


def brief(H):
    e = H[-1]
    st = next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None)
    return 'stop %s run %d | rows0 %.1e end rows %.1e whole %.1e scaled %.1e energy %.1e drag %.1e' % (
        st, len(H) - 1, H[0]['rows'], e['rows'], e['whole'], e['scaled'], e['energy'], e['drag'])


def run(name, out, mode=''):
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), *a, flush=True)
    rec = dict(name=name, mode=mode, builds={})
    for tag, rt in [('std', 1e-10)] + ([('rt', 1e-14)] if 'rt' in mode else []):
        levels.RTOL = rt
        c = Case(name)
        sv = c.sv
        b = rec['builds'][tag] = dict(n=c.dc.n, rtol=rt, most_restoring=max(s['most_restoring'] for s in sv.stats if 'merged' in s),
                                      short=sum(s.get('short', 0) for s in sv.stats), short_rows=sum(s.get('short_rows', 0) for s in sv.stats),
                                      least_row_sv=min(s['least_row_sv'] for s in sv.stats if 'merged' in s), last=sv.last.get('svmin'), arms={})
        log(tag, 'set up', {k: v for k, v in b.items() if k != 'arms'})
        if tag == 'std':
            Ud, pd, info = direct(c.S, c.dc.F, c.dc.G, lambda *a: None)
        c.ref(Ud)
        b['direct'] = dict(info, **c.watch(Ud, pd))
        b['once'] = c.once()
        log(tag, 'once', b['once'])
        fx = lambda r: c.fix(sv.cycle(r))
        arms = [('base', sv.cycle), ('fix', fx)]
        if tag == 'std':
            arms.append(('turned', lambda r: c.fix(sv.cycle(r), 1.0)))
        for k, cy in arms:
            U, H = c.loop(cy, lift=(k == 'base'))
            b['arms'][k] = H
            log(tag, '%-7s' % k, brief(H))
            if k == 'fix':
                U = U + sv.tree(c.dc.G - c.pj(c.B @ U))
                U, H = c.loop(fx, U=U, limit=12)
                b['arms']['fix_then_once'] = H
                log(tag, 'fix, the iterate put back once, then fix again:', brief(H))
            with open(out, 'w') as f:
                json.dump(rec, f, default=lambda o: o.item())
        if 'lan' in mode or tag == 'std':
            for k, cy in arms[:2]:
                b['lanczos_' + k] = c.lanczos(cy)
                log(tag, 'lanczos', k, b['lanczos_' + k])
        with open(out, 'w') as f:
            json.dump(rec, f, default=lambda o: o.item())


if __name__ == '__main__':
    run(*sys.argv[1:])
