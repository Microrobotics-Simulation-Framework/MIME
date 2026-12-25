"""sf.py: j2.py with a second, optional coarse correction (film.py) beside the unchanged loop, and three film scenes. Was: j2.py OUTDIR CASE... [--modes wet,lat] [--limit 40]: one leaf system a mode, the one store, start / read / put-back by face, every step's true error against a direct solve in double-double.
cases: those of cases.py, and th:KIND:PLACE:WIDTH[:WIDTH2[:T]] = a slab with one or two square channels. env: CUT rank cut of the patches, NQ points of the volume rule."""
import argparse, json, os, resource, sys, time, traceback
import numpy as np
import cases

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('case')
ap.add_argument('--modes', default='wet')
ap.add_argument('--limit', type=int, default=40)
ap.add_argument('--loads', default='body,lift')
ap.add_argument('--tail', default='')
ap.add_argument('--control', action='store_true')
ap.add_argument('--film', default='none')
ap.add_argument('--odd', default='')
ap.add_argument('--square', default='')
ap.add_argument('--theta', type=float, default=0.)
ap.add_argument('--finer', type=float, default=1.)
ap.add_argument('--calm', action='store_true')
ap.add_argument('--least', type=int, default=0)
ap.add_argument('--notruth', action='store_true')
a = ap.parse_args()
TH = a.case.split(':')[0] in ('th', 'bx', 'fl')
if not TH:
    os.environ['BODY_R'] = str(7 - float(a.case.split(':')[1]) * float(a.case.split(':')[2]) if a.case[:2] == 'y:' else cases.radius(a.case))
os.environ.setdefault('CUT', '1e-12')                              # between the dead functions of the merges (under 1e-14) and the largest cut that changed nothing (1e-10)
import scipy.sparse as sp
import corr
import film
from dd import DD, mv
from levels import leaf_level, KCUT
from wdisc import WDisc
from wslots import Slots
from facemap import FaceMap, nr

TOL, ROWS, RAUG = 1e-8, 1e-10, 100.0


def scene(name):
    q = name.split(':')
    if q[0] == 'y':                                                   # y:GAP:H:L  a ball in a ball, film of GAP cells all round (eccentric by 0.3 of it), cells of size H
        from geom import Rig
        g, h = float(q[1]), float(q[2])
        return Rig([.13, -.21, .34], [.48, .6, .64], .3 * g * h, h, int(q[3]), 3.0)
    if not TH:
        return cases.make(name)
    import boxrig
    if q[0] == 'bx':                                                  # bx:GAP:H:S  a box in a box, film of GAP cells on all six sides, bent at twelve edges; half size S
        g, h, S = float(q[1]), float(q[2]), float(q[3])
        lo, hi = np.array([-.61, -.37, -.73]) * h - S, np.array([.69, .59, .31]) * h + S
        return boxrig.BoxRig([(lo + g * h, hi - g * h)], 0, None, h, lo, hi)
    if q[0] == 'fl':                                                  # fl:GAP:H:S  one straight film inside one row of cells
        g, h, S = float(q[1]), float(q[2]), float(q[3])
        return boxrig.BoxRig([], 0, None, h, np.array([-S - .4 * h, -S - .3 * h, .21 * h]), np.array([S + .3 * h, S + .4 * h, (.21 + g) * h]))
    w = [float(x) for x in q[3:]]
    return boxrig.throat(w[0], q[1], q[2], w[1] if len(w) > 1 and w[1] else None, w[2] if len(w) > 2 else 0.7)


def truth(Y, P, A, lev, f, y, m, rounds=60 if TH else 30):
    """each forest cut is one row, scaled; residuals in double-double, corrections from corr.py"""
    fo = P.fo
    Zt = fo.Z.T.tocsr()
    q = 1 / np.sqrt(P.cap[fo.t])
    C = corr.Corr(A, sp.vstack([sp.diags(q) @ (fo.Z @ Y.F), Y.Bm]).tocsr(), lev)
    At, Ft = A.T.tocsr(), Y.F.T.tocsr()
    out, inf = [], dict(C.info)
    for block in ([range(f.shape[1])] if not TH else [[k] for k in range(f.shape[1])]):
        C.Z, b = [], list(block)
        U, s, pm, h = DD(np.zeros((Y.n, len(b)))), DD(np.zeros((len(q), len(b)))), DD(np.zeros((3 * Y.nl, len(b)))), []
        for it in range(rounds):
            r = DD(f[:, b]) - mv(At, mv(A, U)) - mv(Ft, mv(Zt, s)) - mv(Y.Bmt, pm)
            c = mv(fo.Z, DD(y[:, b]) - mv(Y.F, U))
            g = DD(m[:, b]) - mv(Y.Bm, U)
            du, dp = C(r.f(), np.concatenate([q[:, None] * c.f(), g.f()]))
            U, s, pm = U + DD(du), s + DD(q[:, None] * dp[:len(q)]), pm + DD(dp[len(q):])
            h.append(float((nr(A @ du) / nr(A @ U.f())).max()))
            if not np.isfinite(h[-1]) or it > 3 and (h[-1] < 1e-18 or it > 14 and min(h[-10:]) > .3 * min(h[:-10])):
                break
        out.append(U.f())
        # its own residual, by the stored system: the force left, measured in the scaled unknowns, and the rows left
        r = (DD(f[:, b]) - mv(At, mv(A, U)) - mv(Ft, mv(Zt, s)) - mv(Y.Bmt, pm)).f()
        inf.setdefault('last', []).append(h[-1]), inf.setdefault('rounds', []).append(len(h))
        inf.setdefault('force', []).append(float((nr(r / np.sqrt(Y.kd)[:, None]) / nr(A @ U.f())).max()))
    C.free()
    if TH and max(inf['last']) > 1e-12:                               # second direct solve, unsymmetric factor of the plain unknowns, for the loads the first does not settle
        import lu
        v = type('V', (), dict(F=Y.F, Bm=Y.Bm, D=A, kd=Y.kd, n=Y.n, nl=Y.nl, Inc=Y.Inc))
        inf['first'] = list(inf['last'])
        for k, x in enumerate(inf['first']):
            if x > 1e-12:
                u, h = lu.solve(v, P, f[:, [k]], y[:, [k]], m[:, [k]])
                if h[-1] < x:
                    inf['last'][k], out[k] = h[-1], u
    return np.concatenate(out, 1), inf


def loop(S, Y, P, f, d, limit, tr, fn, past=2, cyc=None):
    """block CG with one old block; every correction and the field itself put back by face"""
    U = P.start(d)
    Q = KQ = None
    H, hit = [], None
    e0 = nr(S.Dx(U))
    for k in range(limit + 1):
        if k:
            U = U + P.T(P.res(d, U))
        DU = S.Dx(U)
        un = np.maximum(nr(DU), 1e-300)
        h = dict(err=(nr(DU - tr['DU']) / tr['size']).tolist())
        if not TH:
            E = -f.T @ U
            E = Y.D0 + E + E.T + DU.T @ DU
            h['drag'] = float(np.linalg.norm(E - tr['E']) / np.linalg.norm(tr['E']))
        rr = P.rest(f - S.Dty(DU))
        del DU
        left = P.res(d, U)
        rows = P.rows(left) / un
        h['whole'] = float((nr(rr) / fn).max())
        h['rows'] = rows.max()
        Z = cyc(rr)
        h['cycle_rows'] = float((P.rows((P.F @ Z, Y.Bm @ Z)) / un).max())
        Z = P.back(Z)
        t = (rr * Z).sum(0)
        h['neg'] = bool((t < 0).any())
        h['energy'] = float(np.hypot(np.sqrt(abs(t)) / un, nr(S.Dx(P.T(left))) / un).max())
        h['diag'] = float((nr(P.wk * rr) / un).max())
        H.append(h)
        if not np.isfinite(h['energy']):
            break
        if hit is None and h['energy'] < TOL and h['rows'] < ROWS and h['whole'] < TOL and not h['neg']:
            hit = k
        if k == limit or hit is not None and k >= hit + past:
            break
        if Q is not None:
            for _ in range(2):
                Z = Z - Q @ (KQ.T @ Z)
        DZ = S.Dx(Z)
        s = nr(DZ)
        try:
            KQ, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            break
        KQ = S.Dty(KQ)
        U = U + Q @ (Q.T @ rr)
    return U, H, hit, (e0 / tr['size']).tolist()


def loads(Y, P):
    """f, (flux a part, moments), names"""
    nl, n = Y.nl, Y.n
    if not TH:
        y, left = P.fo.route(Y.net)
        return Y.load, (y, Y.gm), ['six'], float(abs(left[P.fo.par < 0]).max() / abs(Y.net).max())
    r = np.random.default_rng(1)
    names = a.loads.split(',')
    x = np.array([l.x0[0] + 0.5 * l.h for l in Y.leaves])
    vol = np.array([l.vol for l in Y.leaves])
    if 'unit' in names:
        far = np.nonzero((x < -1) & (vol > 0.01))[0][0], np.nonzero((x > 1) & (vol > 0.01))[0][-1]
    f, y, m = np.zeros((n, len(names))), np.zeros((len(Y.pi), len(names))), np.zeros((3 * nl, len(names)))
    body = r.standard_normal((nl, 81))
    u = r.standard_normal(n) / np.sqrt(Y.kd)
    for k, q in enumerate(names):
        if q == 'body':
            for c, D, b in zip(Y.cols, Y.D, body):
                f[c, k] += D.T @ b[:len(D)]
        elif q == 'lift':
            y[:, k], m[:, k] = Y.F @ u, Y.Bm @ u
        elif q == 'unit':
            for p, w in P.fo.way(*far):
                y[p, k] += w
    return f, (y, m), names, 0.0


def cell_loops(S, Y, f, d, names, U, o, g):
    """control: the loop and the by-cell map of the earlier build, unchanged (join.py, gmap.py), on the same functions, store and data"""
    import join
    import gmap
    if isinstance(g, Exception):
        o['loops'] = [dict(load=q, stop=None, fail='no factor ' + str(g)[:60]) for q in names if q != 'body']
        print('%-16s cell no factor' % a.case, flush=True)
        return
    g.attach(S)
    st = gmap.Settled(g, S.Bx, S.BTx)
    sums = Y.Inc @ d[0]
    lin = [np.linalg.solve(r, d[1][3 * i:3 * i + 3]) for i, r in enumerate(Y.R3)]
    G = np.concatenate([Y.M4[i] @ np.concatenate([sums[i:i + 1], lin[i]]) for i in range(Y.nl)])
    DU = np.concatenate([S.roots[i].full() @ U[S.cols[i]] for i in range(S.nl)])
    for k, q in enumerate(names):
        if q == 'body':
            continue
        S.F, S.G, S.D0 = f[:, [k]], g.pj(G[:, [k]]), np.zeros((1, 1))
        t = dict(Dx=S.Dx, DU=DU[:, [k]], size=nr(DU[:, [k]]))
        x, H, hit, why = join.loop(S, st.T, st.read, g.pj, st.T, True, 30, lift=st.T, truth=t, mend=True)
        j = hit if hit is not None else len(H) - 1
        for h in H:
            h.pop('E')
        o.setdefault('loops', []).append(dict(load=q, stop=hit, at=j, err=float(max(H[j]['err'])), rows=H[j]['rows'], energy=H[j].get('energy'), why=why))
        print('%-16s cell %-4s stop %s at %d err %.1e rows %.1e energy %s pivot %.0e' % (a.case, q, hit, j, max(H[j]['err']), H[j]['rows'], H[j].get('energy'), g.least_pivot), flush=True)


def main():
    t0 = time.time()
    rec = dict(case=a.case, cut=KCUT, nq=int(os.environ.get('NQ', 4)), limit=a.limit, runs=[])

    def write():
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with open('%s/%s%s.json' % (a.out, a.case.replace(':', '_'), a.tail), 'w') as q:
            json.dump(rec, q, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    for mode in a.modes.split(','):
        o = dict(mode=mode)
        rec['runs'].append(o)
        try:
            Y = WDisc(scene(a.case), 'lat' if mode == 'cell' else mode, a.square or ('2' if a.theta else '') or ('2' if '-q' in a.film or 'tents' in a.film else ''))
            Y.assemble()
            vol = [l.vol / l.h**3 for l in Y.leaves]
            t1 = time.time()
            P = FaceMap(Y)
            o.update(n=Y.n, leaves=Y.nl, parts=len(Y.pi), sets=int(P.fo.ns), lost=Y.lost, smallest=min(vol), koo=float(Y.koo.min()), least_cap=float(P.cap.min() / P.cap.max()), asm=t1 - t0)
            f, d, names, left = loads(Y, P)
            o['names'], o['net_left'] = names, left
            A, lev = Y.sparse_root(), leaf_level(Y)
            films, o['film'] = {}, {}
            for q in a.film.split(';'):
                if q != 'none':
                    k = q.split('-')[1]
                    if k not in films:
                        if k[0] == 'q':                                   # qH,R: w^2 tents of spacing H leaves, fitted within R leaves
                            import sq
                            x = [float(z) * Y.rig.h / 2**Y.rig.L for z in k[1:].split(',')]
                            films[k] = sq.Square(Y, *x)
                            print(a.case, k, 'tents', films[k].C.shape[1], 'kept', films[k].kept, 'functions', max(films[k].sizes), 'fit', np.quantile(films[k].fit, [0, .5, 1]).round(3))
                        elif k in ('tents', 'jtents'):
                            import tents
                            B = films[k] = (tents.Tents if k == 'tents' else tents.Joint)(Y, P.fo)
                            print(a.case, 'tents', B.n, 'of', Y.nl, 'leaves; functions', int(np.median(B.sizes)), max(B.sizes), 'fit', np.quantile(B.fit, [0, .5, 1]).round(3), 'pivot %.0e' % B.pivot, B.parts)
                        else:
                            films[k] = film.Film(Y, P.fo, k)
                        o['film'][k] = dict(bytes=films[k].bytes(), fill=films[k].fill, carriers=films[k].C.nnz, lump=films[k].lumps)
            if a.least:
                import least
                keepD = [D.copy() for D in Y.D]
            if a.notruth:
                U, inf = np.zeros((Y.n, f.shape[1])), dict(last=[1.], force=[1.])
            else:
                U, inf = truth(Y, P, A, lev, f, *d)
            o['reference'] = inf
            DU = A @ U
            tr = dict(E=Y.D0 - f.T @ U - U.T @ f + DU.T @ DU) if not TH else {}
            if tr:
                o['dragmat'] = tr['E'].tolist()
            fn = f + RAUG * (lev.G.T @ Y.G4) if not TH else f
            fn = nr(fn) if not TH else np.maximum(nr(f), nr(A.T @ (A @ P.start(d))) if a.notruth else nr(A.T @ DU))
            t2 = time.time()
            if mode == 'cell':
                import gmap
                try:
                    g = gmap.Graph(Y)
                except (RuntimeError, np.linalg.LinAlgError) as x:
                    g = x
            S = Slots(Y, 'long', calm=a.calm, odd=True if a.square else None, finer=a.finer, theta=a.theta)
            if a.theta:
                q = [sum(q_[2].a.size for q_ in v.patches) for v in S.lv]
                e = S.picked.pop('low')
                old = sum(st_['biggest3'] for st_ in S.stats if 'biggest3' in st_)
                print(a.case, 'theta', a.theta, S.picked, 'least a region', np.quantile(e, [0, .1, .5]).round(3), 'patch numbers', q, 'cubes of the patches %.1e' % old)
                o['picked'], o['patch_numbers'], o['cubes'] = S.picked, q, old
            if a.square:
                print(a.case, 'w^2 hats', len(S.fit), 'fit', np.quantile(S.fit, [0, .5, 1]), 'functions', max(S.sizes))
                print('patch numbers', [sum(q_[2].a.size for q_ in v.patches) for v in S.lv], S.last.a.size)
                o['fit'], o['sizes'] = S.fit, S.sizes
            if a.odd:                                                     # K:M[:a] = K random fields after M cycles; ritz:K[:a] = the K lowest Ritz vectors (a cheat: is it enough to know them?). a: components apart
                import least
                q = a.odd.split(':')
                if q[0] == 'ritz':
                    e, t = least.run(S, Y, P, S.cycle, 100, give=int(q[1]))
                    print(a.case, 'values before', e[:12])
                else:
                    t, e = least.soft(S, P, Y, S.cycle, int(q[0]), int(q[1]))
                    print(a.case, 'left after the last cycle', e)
                size0 = sum(q_[2].a.size for v in S.lv for q_ in v.patches)
                Y2 = WDisc(scene(a.case), mode)
                Y2.assemble()
                S = Slots(Y2, 'long', odd=t, apart=len(q) > 2, calm=a.calm)
                print(a.case, 'patch numbers before', size0, 'after', sum(q_[2].a.size for v in S.lv for q_ in v.patches), flush=True)
            st = S.stats
            o['levels'] = dict(cutmax=max([x['cutmax'] for x in st if 'cutmax' in x] + [S.last_info['cut']]), least=min([x['smallest_kept'] for x in st if 'smallest_kept' in x] + [S.last_info['smin']]),
                               kept_least=S.kept_least, cut_most=S.cut_most, cut_sets=S.cut_sets, gaps=S.gaps, handed=S.handed, short=sum(x.get('short', 0) for x in st), row_sv=min(x['least_row_sv'] for x in st if 'least_row_sv' in x), again=S.changed, count=len(S.lv))
            o['ref_s'], o['build_s'] = t2 - t1, time.time() - t2
            if mode == 'cell':
                cell_loops(S, Y, f, d, names, U, o, g)
                write()
                continue
            # the tree map and the four-row blocks are not used by the loop
            S.lv_M = None
            for v in S.lv:
                v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
            S.T0 = S.last_rows = S.rowid = S.rowblk = None
            tr['DU'] = np.concatenate([S.roots[i].full() @ U[S.cols[i]] for i in range(S.nl)])
            tr['size'] = np.maximum(nr(tr['DU']), 1e-300)
            by = lambda x: int(sum(b.nbytes for b in x))
            o['bytes'] = dict(roots=by(R.a for R in S.roots if R is not None), lists=by(S.cols), patches=sum(by(q[2].a for q in v.patches) for v in S.lv) + S.last.a.nbytes, patch_lists=sum(by(q[0] for q in v.patches) + by(q[1] for q in v.patches) for v in S.lv),
                              transfers=sum(by(m[3] for m in v.M if m[4]) + by(m[2] for m in v.M if m[4]) + v.P2.data.nbytes + v.P2.indices.nbytes + v.P2.indptr.nbytes + v.A2.nbytes + v.J2.nbytes + v.F.nbytes + v.T.nbytes for v in S.lv),
                              vectors=8 * 6 * (6 * Y.n + 2 * (len(Y.pi) + 3 * Y.nl) + 2 * S.ns), **P.bytes_kept())
            o['bytes']['all'] = sum(o['bytes'].values())
            def make(q):
                if q == 'none':
                    return S.cycle
                how, k = q.split('-')
                B = films[k]
                if how == 'out':
                    return lambda r: S.cycle(r) + B(r)
                K = lambda x: S.Dty(S.Dx(x))

                def both(r):                                              # before and after the cycle
                    x = B(r)
                    if how == 'back':                                     # the coarse fields are not in the rows: each is put back
                        x = P.back(x)
                    x = x + S.cycle(P.rest(r - K(x)))
                    return x + B(P.rest(r - K(x)))
                return both
            for arm in a.film.split(';'):
                cyc = make(arm)
                if a.least:
                    o.setdefault('least', {})[arm] = least.run(S, Y, P, cyc, a.least)
                    least.show(a.case, arm, o['least'][arm])
                for q in (names if TH else ['six']):
                    k = [names.index(q)] if TH else list(range(f.shape[1]))
                    P.used, t3 = 0, time.time()
                    x, H, hit, big = loop(S, Y, P, f[:, k], (d[0][:, k], d[1][:, k]), a.limit, dict(DU=tr['DU'][:, k], size=tr['size'][k], E=tr.get('E')), fn[k], cyc=cyc)
                    j = hit if hit is not None else len(H) - 1
                    h = H[j]
                    e = max(h['err'])
                    o.setdefault('loops', []).append(dict(arm=arm, load=q, stop=hit, at=j, err=e, rows=h['rows'], energy=h['energy'], diag=h['diag'], drag=h.get('drag'), start=big, uses=P.used, H=H))
                    print('%-16s %-4s cut %.0e nq %d %-4s stop %s at %d err %.1e rows %.1e energy %.1e whole %.1e diag %.1e drag %s start %.1f cyc rows %.0e | ref %.0e force %.0e | cut %d kept %.1e left %.1e short %d koo %.1e | %.0f MB' % (
                        a.case, arm, KCUT, rec['nq'], q, hit, j, e, h['rows'], h['energy'], h['whole'], h['diag'], h.get('drag') and '%.0e' % h['drag'], max(big), max(z['cycle_rows'] for z in H), max(inf['last']), max(inf['force']),
                        o['levels']['cutmax'], S.kept_least, S.cut_most, o['levels']['short'], o['koo'], o['bytes']['all'] / 1e6), flush=True)
            # symmetry of the corrected cycle
            g = np.random.default_rng(4).standard_normal((Y.n, 2)) * np.sqrt(Y.kd)[:, None]
            r = P.rest(g)
            z = P.back(S.cycle(r))
            q = g.T @ z
            o['asym'] = float(abs(q[0, 1] - q[1, 0]) / np.sqrt(abs(q[0, 0] * q[1, 1])))
        except Exception as x:
            o['fail'] = type(x).__name__ + ' ' + str(x)[:200]
            traceback.print_exc()
        write()
    print('  asym', [r.get('asym') for r in rec['runs']], 'done %.0f s, peak %.2f GiB' % (rec['seconds'], rec['peak'] / 2**30), flush=True)


main()
