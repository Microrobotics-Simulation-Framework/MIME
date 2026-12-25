"""att.py FORM CASE OUT [h L] [budget_s] [seed] [span]: chosen errors against an error bound (check.Check, unchanged). Numbers only.
The answer of the problem is SET (zero, or a known field X0 with F = K X0 in long double), so the true error is the K-norm of a known vector.
Each candidate's E^2 is a quadratic form of the error; its Gram matrix on a span of errors is read from the bound's own leaf loads and lift,
and the least E/truth over the whole span is a small eigenproblem. The worst errors found are then passed through the unchanged bound."""
import json, resource, sys, time
import numpy as np, scipy.linalg as sl
import two, check
from geom import Rig
LD = np.longdouble
nr = np.linalg.norm
FORMS = dict(as_written=dict(), energy=dict(metric='energy'), rows_too=dict(metric='energy', rows=True))


class Mine:
    """own long-double products with K = the sum of the leaf squares"""
    def __init__(s, P):
        g = {}
        for c, R in enumerate(P.R):
            g.setdefault(R.shape, []).append(c)
        s.g = [(np.array([P.cols[i] for i in cs]), np.array([P.R[i] for i in cs]).astype(LD)) for cs in g.values()]

    def en(s, x):
        x = np.asarray(x, LD)
        e = np.zeros(x.shape[1], LD)
        for cols, R in s.g:
            v = R @ x[cols]
            e += (v * v).sum((0, 1))
        return np.sqrt(e).astype(float)

    def K(s, x):
        x = np.asarray(x, LD)
        y = np.zeros_like(x)
        for cols, R in s.g:
            np.add.at(y, cols, np.swapaxes(R, 1, 2) @ (R @ x[cols]))
        return y


class Spy(check.Check):
    """the bound, with its leaf answers and its lift kept when asked"""
    spy = False

    def eta(s, t, dt=LD):
        if not s.spy:
            return super().eta(t, dt)
        t = np.asarray(t, dt)
        Y, e = [], 0
        for c, l, Q in s.Q.blocks(dt):
            y = Q @ t[l]
            e = e + (y * y).sum((0, 1))
            Y.append(np.asarray(y, float).reshape(-1, y.shape[-1]))
        s.Y.append(np.concatenate(Y))
        return np.sqrt(e)

    def en(s, x):
        if s.spy:
            s.W.append(s.P.D @ np.asarray(x, float))
            s.V.append(np.asarray(x, float))
        return super().en(x)

    def leafrows(s):
        o, m = 0, {}
        for c, l, Q in s.Q.g:
            k = Q.shape[1]
            for j, cc in enumerate(c):
                m[int(cc)] = (o + j * k, o + j * k + k)
            o += len(c) * k
        return m


def tip(name, h, L):
    """tip-KIND-K: pose q3 moved so that the outer wall (radius 7, fluid inside) passes 10^-K inside a lattice corner, edge or face, on the side away from the film:
    the fluid piece left in the cell beyond is of volume about delta^3 (corner), delta^2.5 (edge), delta^2 (face)."""
    _, kind, k = name.split('-')
    dl = 10.0**-float(k)
    r0 = two.rig_of('q3')
    off, d = np.array(r0.off, float), np.array(r0.d, float)
    org = np.array([-8.0, -8.0, -8.0])
    sg = -np.sign(d)
    sg[sg == 0] = 1
    if kind == 'corner':
        n = sg / np.sqrt(3)
        v = org + h * np.round((off + 7 * n - org) / h)
        w = v - off
        off = off + w / np.linalg.norm(w) * (np.linalg.norm(w) - 7 + dl)
    elif kind == 'edge':
        n = np.array([sg[0], sg[1], 0]) / np.sqrt(2)
        v = org + h * np.round((off + 7 * n - org) / h)
        w = (v - off)[:2]
        off[:2] = off[:2] + w / np.linalg.norm(w) * (np.linalg.norm(w) - 7 + dl)
    else:
        i = int(np.argmin(np.abs(d)))
        X = float(np.clip(org[i] + h * np.round((off[i] + 7 * sg[i] - org[i]) / h), -8 + h, 8 - h))
        off[i] = X + sg[i] * dl - 7 * sg[i]
    return Rig(off, d, r0.ecc, h, L, 3.0)


def main(form, name, out, h=None, L=None, budget=2400, seed=1, m=192):
    t0 = time.time()
    budget, seed = float(budget), int(seed)
    if name.startswith('tip-'):
        rg = tip(name, float(h), int(L))
        two.rig_of = lambda c: rg
    elif h and float(h) > 0:
        r0 = two.rig_of(name)
        two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = two.code_b(name)
    rng = np.random.default_rng(sum(map(ord, name + form)) * 7919 + seed)
    log = lambda *a: print('[%5.0f]' % (time.time() - t0), *a, flush=True)
    n, N = P.n, P.N
    rec = dict(form=form, case=name, h=h, L=L, leaves=N, unknowns=n, least_share=float(P.share.min()), cut=int(P.cut.sum()), spans=[], loads=0)

    def save():
        rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(out, 'w'), indent=0, default=lambda v: v.item() if hasattr(v, 'item') else str(v))
    M = Mine(P)
    K = Spy(P, **FORMS[form])
    rec['work'] = K.work
    log(form, name, N, n, 'built')
    Z1, Z4 = np.zeros((n, 1)), np.zeros((4 * N, 1))
    D = P.D.tocsr()
    Kd = lambda X: D.T @ (D @ X)
    dK = K.dK
    # largest value of K against its diagonal (power steps)
    v = rng.standard_normal((n, 1))
    for _ in range(25):
        v = Kd(v) / dK[:, None]
        lam = float(nr(v))
        v /= lam
    rec['top_over_diagonal'] = lam
    om = 1 / lam

    def smooth(X, k):
        for _ in range(k):
            X = X - om * Kd(X) / dK[:, None]
        return X

    def call(X, spy=False, **kw):
        """the bound on the columns of X (answer zero unless F, c given), in batches"""
        o = {}
        K.spy = spy
        if spy:
            K.Y, K.W, K.V = [], [], []
        Y0, Y1, W, V = [], [], [], []
        for i in range(0, X.shape[1], 48):
            q = K(X[:, i:i + 48], 1e-8, **({'F': Z1, 'c': Z4} | kw))
            for a in ('E', 'none', 'rim', 'void', 'void_rim', 'void_none', 'lift', 'lift_left', 'xK', 'certified'):
                o.setdefault(a, []).append(np.asarray(q[a]))
            o.setdefault('sum_none', []).append(q['sum'][0])
            o.setdefault('sum_rim', []).append(q['sum'][1])
            if spy:
                Y0.append(K.Y[0]), Y1.append(K.Y[1]), W.append(K.W[0]), V.append(K.V[0])
                K.Y, K.W, K.V = [], [], []
        rec['loads'] += X.shape[1]
        K.spy = False
        o = {a: np.concatenate(v) for a, v in o.items()}
        if spy:
            o['Y0'], o['Y1'], o['W'], o['V'] = np.hstack(Y0), np.hstack(Y1), np.hstack(W), np.hstack(V)
        return o

    def stats(q, tr):
        with np.errstate(all='ignore'):
            f = lambda a: [float(x) for x in np.asarray(q[a], float) / tr]
            return dict(E=f('E'), rim=f('rim'), none=f('none'), lift=f('lift'), void=[int(x) for x in q['void']], void_rim=[int(x) for x in q['void_rim']], sum_rim=[float(x) for x in q['sum_rim']], sum_none=[float(x) for x in q['sum_none']],
                        lift_left=[float(x) for x in q['lift_left']], certified=[int(x) for x in q['certified']])

    X0 = smooth(rng.standard_normal((n, 1)), 30)
    X0L = np.asarray(X0, LD)
    F0 = M.K(X0L)
    c0 = K.rows(X0L)
    s0 = float(M.en(X0L)[0])
    rec['mine_against_theirs'] = float(abs(K.en(X0L)[0] / s0 - 1))
    lr = K.leafrows()
    best = []                                                        # (ratio, vector): the worst errors found so far

    def span(nm, X, holes=(), again=True):
        """least E/truth over the span of the columns of X; the worst passed through the unchanged bound"""
        X = X / np.maximum(M.en(X), 1e-300)
        q = call(X, spy=True)
        tr = M.en(X)
        DX = D @ X
        GK = DX.T @ DX
        w, U = np.linalg.eigh(GK)
        k = w > 1e-10 * w[-1]
        T = U[:, k] / np.sqrt(w[k])
        r = dict(name=nm, m=X.shape[1], rank=int(k.sum()), each=stats(q, tr))
        r['each_summary'] = dict(E_least=float(np.nanmin(r['each']['E'])), E_median=float(np.nanmedian(r['each']['E'])), E_most=float(np.nanmax(r['each']['E'])), void=int(sum(r['each']['void'])), left_most=float(max(r['each']['lift_left'])))
        del r['each']['sum_none'], r['each']['certified'], r['each']['void_rim']
        ok = np.isfinite(q['Y1']).all() and np.isfinite(q['Y0']).all() and np.isfinite(q['W']).all()
        r['finite'] = bool(ok)
        if not ok:
            rec['spans'].append(r)
            save()
            return
        GW = q['W'].T @ q['W']
        ver = []
        for cand, Y in (('rim', q['Y1']), ('none', q['Y0'])):
            GM = Y.T @ Y + GW
            A = T.T @ GM @ T
            lam_, u = np.linalg.eigh((A + A.T) / 2)
            r['least_' + cand] = [float(np.sqrt(max(x, 0))) for x in lam_[:6]]
            r['least_raw_' + cand] = float(lam_[0])
            r['most_' + cand] = float(np.sqrt(lam_[-1]))
            r['median_' + cand] = float(np.sqrt(np.median(lam_)))
            ver.append(X @ (T @ u[:, :4 if cand == 'rim' else 2]))
            if cand == 'rim':
                for hname, c in holes:                               # control: one leaf's table read 3 % low: does the span see it?
                    a, b = lr[c]
                    Yc = Y[a:b]
                    A2 = T.T @ (GM - (1 - 0.97**2) * (Yc.T @ Yc)) @ T
                    r.setdefault('hole', []).append((hname, float(np.sqrt(max(np.linalg.eigvalsh((A2 + A2.T) / 2)[0], 0)))))
                low = X @ (T @ u[:, :24])
        Yv = np.hstack(ver)
        Yv = Yv / M.en(Yv)
        qv = call(Yv)
        r['worst_through'] = stats(qv, M.en(Yv))
        for e, v in zip(r['worst_through']['E'], Yv.T):
            best.append((e, v))
        # the same worst errors beside a known answer X0, at relative sizes; and whether a planted error is certified
        r['beside'] = {}
        for eps in (1e-6, 2e-8, 1e-10, 1e-13):
            x = X0L + np.asarray(Yv * (eps * s0), LD)
            e = x - X0L
            r['beside']['%g' % eps] = stats(call(x, F=F0, c=c0), M.en(e))
        r['low24'] = None
        rec['spans'].append(r)
        log(nm, r['m'], r['rank'], 'least rim %.6f none %.4g | median %.3g most %.3g | through %s | beside 1e-13 %s | each %s | holes %s' % (r['least_rim'][0], r['least_none'][0], r['median_rim'], r['most_rim'], ['%.5f' % v for v in r['worst_through']['E']],
            ['%.4f' % v for v in r['beside']['1e-13']['E']], r['each_summary'], r.get('hole')))
        save()
        if again and r['least_rim'][0] < 0.999 * min(r['worst_through']['E'][:4]):
            # the Gram matrices lost digits (the span is nearly dependent in energy): the same span once more on an energy-orthonormal basis
            Xo = X @ T
            for _ in range(2):
                DXo = D @ Xo
                w2, U2 = np.linalg.eigh(DXo.T @ DXo)
                Xo = Xo @ (U2 / np.sqrt(np.maximum(w2, 1e-300)))
            try:
                return span(nm + '_orth', Xo, holes, again=False) or (low, q)
            except Exception as ex:
                log('orth failed', repr(ex))
        return low, q

    m = int(m)
    small = np.argsort(P.share)
    def units(ix):
        A = np.zeros((n, len(ix)))
        A[ix, np.arange(len(ix))] = 1
        return A
    def local(leaves):
        A = np.zeros((n, len(leaves)))
        for j, c in enumerate(leaves):
            A[P.cols[c], j] = rng.standard_normal(len(P.cols[c])) / np.sqrt(dK[P.cols[c]])
        return A
    lows = []
    # 1: every unknown of the smallest pieces
    ix = []
    for c in small:
        ix += [i for i in P.cols[c] if i not in ix]
        if len(ix) >= m:
            break
    out_ = span('smallest_pieces', units(np.array(ix[:m])), holes=[('smallest', int(small[0])), ('second', int(small[1])), ('third', int(small[2]))])
    if out_:
        lows.append(out_[0])
    # 2: the wrong leaf, with and without its load
    wr = []
    ys = smooth(rng.standard_normal((n, 1)), 20)
    ys = ys / M.en(ys)
    for c in small[:4]:
        i = slice(K.off[c], K.off[c + 1])
        priv = P.cols[c][K.w1[i] == 0]
        for kind, sup in (('own', priv), ('all', P.cols[c])):
            if len(sup) == 0:
                continue
            e = np.zeros((n, 6))
            e[sup] = rng.standard_normal((len(sup), 6)) / np.sqrt(dK[sup])[:, None]
            e = e / M.en(e)
            for amp in (3., 1e3):
                x = ys + amp * e
                tr = M.en(x)
                a, b = stats(call(x), tr), stats(call(x, drop_leaf=int(c)), tr)
                wr.append(dict(leaf=int(c), share=float(P.share[c]), kind=kind, held_alone=int(len(priv)), amp=amp, kept_E=a['E'], kept_void=a['void'], drop_E=b['E'], drop_rim=b['rim'], drop_none=b['none'], drop_void=b['void'], drop_void_rim=b['void_rim'], drop_sum_none=b['sum_none'], drop_sum_rim=b['sum_rim']))
    rec['wrong_leaf'] = wr
    log('wrong leaf', [(w['kind'], w['amp'], '%.3g' % min(w['kept_E']), '%.3g' % min(w['drop_E']), sum(w['drop_void'])) for w in wr])
    save()
    # 3: unknowns of least energy
    out_ = span('least_energy_unknowns', units(np.argsort(dK)[:m]))
    if out_:
        lows.append(out_[0])
    # 4: fields
    A = [smooth(rng.standard_normal((n, 8)), k) for k in (0, 1, 2, 3, 5, 8, 12, 18, 26, 36, 50, 70)]
    B_ = rng.standard_normal((n, 12))
    R_ = []
    for k in range(8):
        B_ = Kd(B_) / dK[:, None]
        B_ = B_ / nr(B_, axis=0)
        R_.append(B_.copy())
    out_ = span('smooth_and_rough', np.hstack(A + R_))
    if out_:
        lows.append(out_[0])
    # 5: row-defect fields, and the row defect test
    g = K.Bk.T @ rng.standard_normal((K.Bk.shape[0], m))
    out_ = span('row_defect', np.hstack([g[:, :m // 2], g[:, m // 2:] / dK[:, None]]))
    if out_:
        lows.append(out_[0])
        yk = smooth(rng.standard_normal((n, 6)), 15)
        q = call(yk, spy=True)
        yk = yk - q['V']                                             # the rows met, as far as the bound's own lift meets them
        yk = yk / M.en(yk)
        u = (K.Bk.T @ rng.standard_normal((K.Bk.shape[0], 6))) / dK[:, None]
        u = u / M.en(u)
        rd = {}
        for dl in (0., 1e-10, 1e-8, 1e-5, 1e-2, 1.):
            x = yk + dl * u
            s_ = stats(call(x), M.en(x))
            s_['eta'] = [float(np.sqrt(max(a * a - b * b, 0))) for a, b in zip(s_['E'], s_['lift'])]
            rd['%g' % dl] = {k_: s_[k_] for k_ in ('E', 'eta', 'lift', 'lift_left')}
        rec['row_defect'] = rd
        log('row defect', {k_: ('%.4f' % min(v_['E']), '%.4f' % min(v_['eta'])) for k_, v_ in rd.items()})
        save()
    # 6: one random field a cut leaf; 7: leaves at level jumps
    cut = np.flatnonzero(P.cut)
    if len(cut):
        out_ = span('cut_leaves', local(rng.choice(cut, m, replace=len(cut) < m)))
        if out_:
            lows.append(out_[0])
    jp = np.flatnonzero((P.jump > 0) | P.coarse)
    if len(jp):
        out_ = span('level_jumps', local(rng.choice(jp, m, replace=len(jp) < m)))
        if out_:
            lows.append(out_[0])
    # 8...: spans of the worst found, their smoothed copies and their restrictions to random halves of the leaves
    rnd = 0
    while time.time() - t0 < budget and lows:
        per = (time.time() - t0) / max(rec['loads'], 1)
        if time.time() - t0 + per * (m + 60) > budget + 300:
            break
        Lw = np.hstack([l[:, :max(1, 64 // len(lows))] for l in lows])[:, :64]
        mask = np.zeros((n, Lw.shape[1]))
        for j in range(Lw.shape[1]):
            for c in rng.choice(N, N // 2, replace=False):
                mask[P.cols[c], j] = 1
        out_ = span('worst_round_%d' % rnd, np.hstack([Lw, smooth(Lw, 1 + rnd), Lw * mask]))
        rnd += 1
        if not out_:
            break
        lows = [out_[0]] + lows[:3]
    rec['done'] = True
    save()
    log('done', rec['loads'], rec['peak_gib'])


if __name__ == '__main__':
    main(*sys.argv[1:])
