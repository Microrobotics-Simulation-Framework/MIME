"""bend.py OUT SEED I [I ...] [KEY=VALUE]: a bent duct between two chambers; three solver loops, each against a dense orthogonal solve of its own stored system, a sparse one, and a system made so that its answer is known; and faults put in on purpose.
KEY: forms joined,lean,cell, L nested levels."""
import json, os, resource, sys, time, traceback, types
os.environ['CUT'] = '1e-12'
OUT, SEED = sys.argv[1], int(sys.argv[2])
IDS = [int(x) for x in sys.argv[3:] if '=' not in x]
OPT = dict(x.split('=') for x in sys.argv[3:] if '=' in x)
sys.argv = ['core.py', OUT, 'th:x']
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import poly, disc, core, lean, levels, block, two
from dense import Dense, mul, LD
from core import WDisc, Slots, FaceMap
nr = lambda x: np.sqrt((x**2).sum(0))
FORMS = OPT.get('forms', 'joined,lean,cell').split(',')
LIMIT = int(OPT.get('limit', 90))


def tree(ends, wt, nl):
    """rows as sums over the far side of each part of a spanning tree of the widest parts"""
    m = sp.coo_matrix((-wt, (ends[:, 0], ends[:, 1])), (nl, nl)).tocsr()
    m = cg.minimum_spanning_tree(sp.csr_matrix((m.data - 1e-300, m.indices, m.indptr), m.shape))
    m = (m + m.T).tocsr()
    seen, r, c, k = np.zeros(nl, bool), [], [], 0
    for a in range(nl):
        if seen[a]:
            continue
        o, pr = cg.breadth_first_order(m, a, directed=False)
        seen[o] = True
        sub = {i: [i] for i in o.tolist()}
        for i in o[:0:-1].tolist():
            r += [k] * len(sub[i])
            c += sub[i]
            k += 1
            sub[pr[i]] += sub.pop(i)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), (k, nl))


def csr(D, cols, n):
    off = np.cumsum([0] + [len(d) for d in D])
    r = np.concatenate([np.repeat(np.arange(len(d)) + o, d.shape[1]) for d, o in zip(D, off)])
    A = sp.csr_matrix((np.concatenate([d.ravel() for d in D]), (r, np.concatenate([np.tile(c, len(d)) for d, c in zip(D, cols)]))), (off[-1], n))
    A.eliminate_zeros()
    return A, np.repeat(np.arange(len(D)), np.diff(off))


def judge(o, name, A, leaf, wide, U, V, hit, H, extra=None):
    """V: the answer held true. err: whole energy norm; rooms: the same over the wide leaves only, against the flow there"""
    d, t = A @ (U - V), A @ V
    w = wide[leaf]
    e = dict(stop=hit, steps=len(H) - 1, err=float(nr(d).max() / nr(t).max()), rooms=float(nr(d[w]).max() / max(nr(t[w]).max(), 1e-300)), share=float(nr(t[w]).max() / nr(t).max()),
             reads={k: float(np.max(H[-1].get(k, 9))) for k in ('whole', 'rows', 'energy')})
    e.update(extra or {})
    o[name] = e


def truths(o, A, C0, R, leaf, f, g):
    """dense first; the sparse one beside it. -> the dense answer, its multipliers"""
    t = time.time()
    De = Dense(A, C0, R)
    u, p, h = De.solve(f, g)
    o['dense'] = dict(De.info, **h, seconds=time.time() - t)
    t = time.time()
    try:
        u2, _, h2 = two.settled(A, C0, R, f, g, leaf)
        V = mul(A, u)
        o['sparse'] = dict(last=h2['last'], rows=h2['rows'], force=h2['force'], apart=(nr(mul(A, u2) - V) / nr(V)).astype(float).tolist(), seconds=time.time() - t)
    except Exception as x:
        o['sparse'] = dict(fail=str(x)[:200])
    return De, u, p


def known(De, u, p, R):
    """a system whose answer is u by construction: f and g formed from u and p in 80 bits, then rounded; and the size of that rounding in the answer (energy, relative)"""
    U = u.astype(float).astype(LD)
    f = mul(De.At, mul(De.A, U)) + mul(De.Ct, mul(De.Rt, p))
    g = mul(De.C0, U)
    ff, gg = f.astype(float), g.astype(float)
    r = De.step((f - ff).astype(float), (mul(De.R, g - gg)).astype(float))[2] / nr(mul(De.A, U)).astype(float)
    return U.astype(float), ff, gg, float(r.max())


def weakest(S, P, A, steps, q0):
    """least and largest value of (cycle x stiffness) on fields without rows left: Lanczos in the energy product with full re-orthogonalisation, from the answer under a white load, which holds every direction at like energy. The square root of the least is the most a reading can fall short of the error"""
    q = q0 / nr(A @ q0)
    Q, KQ, T, out = [q], [A.T @ (A @ q)], np.zeros((steps, steps)), []
    for k in range(steps):
        w = P.back(S.cycle(P.rest(KQ[k])))
        for _ in range(2):
            c = np.array([(a * w).sum() for a in KQ])
            T[:k + 1, k] += c
            w = w - np.concatenate(Q, 1) @ c[:, None]
        b = nr(A @ w)[0]
        if k % 10 == 9 or k == steps - 1:
            e = np.linalg.eigvalsh(np.triu(T[:k + 1, :k + 1]) + np.triu(T[:k + 1, :k + 1], 1).T)
            out.append((k + 1, float(e[0]), float(e[1]), float(e[-1])))
        if not b > 1e-14 or k == steps - 1:
            break
        Q.append(w / b), KQ.append(A.T @ (A @ Q[-1]))
    return out


def one(i):
    t0 = time.time()
    kind = OPT.get('kind', '')
    c = poly.harder(SEED, i, kind) if kind in ('deep', 'line') else poly.draw(SEED, i)
    if kind == 'again':
        c['nest'] = 2.0
    if 'L' in OPT:
        c['L'] = int(OPT['L'])
    rec = dict(scene=c)
    tag = '%s/s%s%d_%d.json' % (OUT, kind, SEED, i)

    def rig():
        return poly.make(c)

    def write():
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(tag, 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    q = rig()
    rand = np.random.default_rng((SEED, i, 5))
    if 'joined' in FORMS or 'lean' in FORMS:
        o = rec['face'] = {}
        try:
            levels.KCUT = 1e-12
            Y = WDisc(q, 'wet')
            vol = np.array([l.vol / l.h**3 for l in Y.leaves])
            mid = np.array([l.x0 + l.h * l.md for l in Y.leaves])
            big = np.array([l.vol for l in Y.leaves])
            o['volume_error'] = float(big.sum() / q.volume - 1)
            Y.assemble()
            nl, n = Y.nl, Y.n
            P = FaceMap(Y)
            sd = q.side(mid)
            ia, ib = int(np.argmax(np.where(sd > 0, big, 0))), int(np.argmax(np.where(sd < 0, big, 0)))
            A, leaf = csr(Y.D, Y.cols, n)
            f, y, m = np.zeros((n, 3)), np.zeros((len(Y.pi), 3)), np.zeros((3 * nl, 3))
            f[:, 0] = A.T @ rand.standard_normal(A.shape[0])
            u = rand.standard_normal(n) / np.sqrt(Y.kd)
            y[:, 1], m[:, 1] = Y.F @ u, Y.Bm @ u
            for a, w in P.fo.way(ia, ib):
                y[a, 2] += w
            C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
            R = sp.block_diag([tree(Y.pi, np.asarray(Y.area), nl) @ Y.Inc, sp.identity(3 * nl)]).tocsr()
            wide = vol > .2
            o.update(n=n, leaves=nl, parts=len(Y.pi), sets=int(P.fo.ns), lost=Y.lost, least=float(vol.min()), wide=int(wide.sum()), rows=R.shape[0], set_up=time.time() - t0)
            De, ut, pt = truths(o, A, C0, R, leaf, f, np.vstack([y, m]))
            U = ut.astype(float)
            sz = nr(A @ U)
            K = known(De, (ut[:, :1] / sz[0] + ut[:, 2:] / sz[2]), pt[:, :1] / sz[0] + pt[:, 2:] / sz[2], R)
            o['known_rounding'] = K[3]
            np_ = len(Y.pi)
            loads = [('body', f[:, :1], y[:, :1], m[:, :1], U[:, :1]), ('lift', f[:, 1:2], y[:, 1:2], m[:, 1:2], U[:, 1:2]), ('unit', f[:, 2:], y[:, 2:], m[:, 2:], U[:, 2:]), ('known', K[1], K[2][:np_], K[2][np_:], K[0])]
            # faults: the flow asked through one part off by 1 per cent of the flow there, or of a unit energy's flow where it carries none
            fl = Y.F @ U
            cap = np.sqrt(np.asarray(Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)).ravel())
            pa = int(rand.integers(np_))
            thin = np.flatnonzero(np.minimum(vol[Y.pi[:, 0]], vol[Y.pi[:, 1]]) < .05)
            pb = int(rand.choice(thin)) if len(thin) else pa
            for nm, a, k in (('fault_any', pa, 0), ('fault_thin', pb, 0), ('fault_unit', pb, 2)):
                y2 = y[:, k:k + 1].copy()
                y2[a] += .01 * fl[a, k]
                # what this fault does to the exact answer, by the dense solve
                dg = np.vstack([y2 - y[:, k:k + 1], 0 * m[:, k:k + 1]])
                o.setdefault('expect', {})[nm] = float(nr(A @ De.solve(np.zeros((n, 1)), dg)[0].astype(float))[0] / sz[k])
                loads.append((nm, f[:, k:k + 1], y2, m[:, k:k + 1], U[:, k:k + 1]))
            write()
            fns = [np.maximum(nr(F_), nr(A.T @ (A @ u_))) for _, F_, _, _, u_ in loads]
            if 'joined' in FORMS:
                S = Slots(Y, 'long')
                for v in S.lv:
                    v.M = [(q_[0], None, q_[2], q_[3], None if q_[4] is None else True) for q_ in v.M]
                S.T0 = S.last_rows = S.rowid = S.rowblk = None
                o['joined'] = {}
                for (nm, F_, y_, m_, u_), fn in zip(loads, fns):
                    DU = S.Dx(u_)
                    x, H, hit, _ = core.loop(S, Y, P, F_, (y_, m_), LIMIT, dict(DU=DU, size=nr(DU)), fn, 0)
                    judge(o['joined'], nm, A, leaf, wide, x, u_, hit, H)
                    write()
                if OPT.get('eig'):
                    o['weakest'] = weakest(S, P, A, min(int(OPT['eig']), n), U[:, :1])
                del S
        except Exception as x:
            o['fail'] = '%s: %s' % (type(x).__name__, str(x)[:300])
            traceback.print_exc()
        if 'lean' in FORMS and 'dense' in o:
            try:
                Yn = lean.LDisc(rig())
                Yn.assemble()
                Pn = lean.face_map(Yn, FaceMap)
                Sn = lean.LSlots(Yn)
                o['lean'] = {}
                for (nm, F_, y_, m_, u_), fn in zip(loads, fns):
                    x, H, hit = lean.loop(Sn, Yn, Pn, F_, (y_, m_), LIMIT, fn, 0)
                    judge(o['lean'], nm, A, leaf, wide, x, u_, hit, H)
                    write()
            except Exception as x:
                o['lean_fail'] = '%s: %s' % (type(x).__name__, str(x)[:300])
                traceback.print_exc()
        De = None
        write()
    if 'cell' in FORMS:
        o = rec['cell'] = {}
        try:
            import slots, gmap
            levels.KCUT = 1e-14
            dc = disc.Disc(rig())
            vol = np.array([l.vol / l.h**3 for l in dc.leaves])
            big = np.array([l.vol for l in dc.leaves])
            mid = np.array([l.x0 + l.h * l.md for l in dc.leaves])
            sd = q.side(mid)
            ia, ib = int(np.argmax(np.where(sd > 0, big, 0))), int(np.argmax(np.where(sd < 0, big, 0)))
            dc.assemble()
            nl, n = len(dc.leaves), dc.n
            A, leaf = csr(dc.D, dc.cols, n)
            rowc = [c_ for c_ in dc.cols]
            B, _ = csr(dc.B, rowc, n)
            f, g = np.zeros((n, 3)), np.zeros((4 * nl, 3))
            f[:, 0] = A.T @ rand.standard_normal(A.shape[0])
            g[:, 1] = B @ (rand.standard_normal(n) / np.sqrt(dc.diag))
            g[:, 0] = 1e-3 * g[:, 1]                                  # this loop measures rows against the rows asked: they may not be nought
            g[4 * ia:4 * ia + 4, 2], g[4 * ib:4 * ib + 4, 2] = dc.Mb[ia][:, 0], -dc.Mb[ib][:, 0]
            e = np.array(dc.edges)
            M = tree(e, np.minimum(big[e[:, 0]], big[e[:, 1]]), nl)
            R0 = (M @ sp.diags(1 / dc.m00)).tocoo()
            rest = np.setdiff1d(np.arange(4 * nl), np.arange(0, 4 * nl, 4))
            R = sp.csr_matrix((np.concatenate([R0.data, np.ones(len(rest))]), (np.concatenate([R0.row, M.shape[0] + np.arange(len(rest))]), np.concatenate([4 * R0.col, rest]))), (M.shape[0] + len(rest), 4 * nl))
            wide = vol > .2
            o.update(n=n, leaves=nl, edges=len(e), rows=R.shape[0])
            De, ut, pt = truths(o, A, B, R, leaf, f, g)
            U = ut.astype(float)
            sz = nr(A @ U)
            K = known(De, (ut[:, :1] / sz[0] + ut[:, 2:] / sz[2]), pt[:, :1] / sz[0] + pt[:, 2:] / sz[2], R)
            De = None
            o['known_rounding'] = K[3]
            loads = [(nm, f[:, k:k + 1], g[:, k:k + 1], U[:, k:k + 1]) for k, nm in enumerate(('body', 'lift', 'unit'))] + [('known', K[1], K[2], K[0])]
            dc.F, dc.G, dc.D0 = f[:, :1], g[:, :1], np.zeros((1, 1))
            mp = gmap.Graph(dc)
            S = slots.Slots(dc, 'long')
            mp.attach(S)
            st = gmap.Settled(mp, S.Bx, S.BTx)
            for nm, F_, G_, u_ in loads:
                S.F, S.G, S.D0 = F_, mp.pj(G_), np.zeros((1, 1))
                x, H, hit, why = block.loop(S, st.T, st.read, mp.pj, st.T, True, LIMIT, None, lift=st.T, past=0, final=0, mend=True)
                for h in H:
                    h.pop('E')
                judge(o, nm, A, leaf, wide, x, u_, hit, H, dict(why=why))
                write()
        except Exception as x:
            o['fail'] = '%s: %s' % (type(x).__name__, str(x)[:300])
            traceback.print_exc()
    write()
    a = lambda r, k: ' '.join('%s %s %.0e/%.0e' % (nm, r[k][nm]['stop'], r[k][nm]['err'], r[k][nm]['rooms']) for nm in r.get(k, {}) if isinstance(r[k][nm], dict) and 'stop' in r[k][nm])
    F = rec.get('face', {})
    print('%d gap %.1e ang %.0f duct %d tilt %s L%d n %s leaves %s sets %s least %.0e | dense left %s sparse %s known %s' % (i, c['gap'], c['angle'], c['duct'], c['tilt'] and '%.0e' % c['tilt'], c['L'], F.get('n'), F.get('leaves'), F.get('sets'), F.get('least', 0), F.get('dense', {}).get('left'), F.get('sparse', {}).get('apart', F.get('sparse')), F.get('known_rounding')))
    print("   weakest", (F.get("weakest") or [None])[-1])
    print('   joined', a(F, 'joined'), '\n   lean', a(F, 'lean'), F.get('lean_fail', ''), '\n   cell', a(rec, 'cell'), rec.get('cell', {}).get('fail', ''), 'dense left', rec.get('cell', {}).get('dense', {}).get('left'), '%.0f s %.1f GiB' % (rec['seconds'], rec['peak']), flush=True)


os.makedirs(OUT, exist_ok=True)
for i in IDS:
    try:
        one(i)
    except Exception:
        traceback.print_exc()
