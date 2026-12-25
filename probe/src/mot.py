"""slow flow with inertia of fluid and body (no transport term), backward steps of fixed size on a fixed lattice: the unchanged solver (a) and the one with film functions (d), side by side.
python mot.py OUT.json case=press|slide|fall|close|osc h=1 dt=.05 n=40 g0=2.001 V=1 rho=1 F=1000 mass=300 x=.21 y=.37
Every step: new place, quadrature on new and old boundary, the old velocity read at the new points (inside the old body: the body's own velocity)."""
import sys, json, time, numpy as np, scipy.sparse as sp
import model as M, space as SP, geo as G, filmlift as FL, cases
from solve import System, rowdiag
from front import cell_elements, cell_centres
import filmx
from form import leaf_of, OPT, weighted_rows, ring_rows, gapsum, add_lifts
ARMS = ('a', 'd', 'm', 'h')                                                       # present form; earlier film form; the frozen form: rows 1, x / G^2, y / G^2, free film functions, ring pressures; h rows 1, xt, yt and the volume term, no ring

FLS = np.array([[1., 0, 0, 0], [0, .5, .5, 0], [0, .5, .5, 0], [0, 0, 0, 1.]])


class State: pass


def frame(s, opt, old):
    """everything that belongs to one place of the body"""
    q = State(); q.body = s.body; g = q.g = s.geom(); C = s.cells(ext=(s.lo - 1, s.hi + 1)); tr = q.tr = SP.Tree(C, opt['h']); fl = q.fl = FL.Films(s, g)
    SP.SEE = [np.concatenate([r.Me for r in fl.ring]), opt['see'] * np.concatenate([np.r_[l, l[-1]] for l in (np.diff(r.s) for r in fl.ring)])]
    Z = SP.quadrature(tr, g, opt['qtol'], int(opt['ng']), extra=() if old is None else (old.g,)); o = q.o = s.ops(tr, g, *Z); return q


def step(s, opt, q, old, rho, dt, U, free=None, u_old=None):
    """old: dict arm -> vector of the last step (or None: steady start). U: rigid velocity (scene axes) with the walls' 1.  free: (mass matrix, load, old U) when the body moves by itself"""
    o, tr, g = q.o, q.tr, q.g; W, X = o.W, o.X; nr = s.nr; B, _, pb = M.o_rows(s, tr, g, o, np.zeros(len(W), int)); n2 = 2 * tr.n; B = B.tocsr(); n0 = o.nU
    T, D = q.fl.lift(X); o.T, o.dT = np.concatenate([o.T, T], 2), np.concatenate([o.dT, D], 3); nU = o.nU = o.T.shape[2]; Bw, Uw, bw = weighted_rows(o, pb, gapsum(o.F), True); Uw[:, n0:] = 0
    raw = np.einsum('q,qak,qal->kl', W, o.dT.reshape(len(W), 4, nU), np.einsum('ab,qbl->qal', M.FL, o.dT.reshape(len(W), 4, nU))); r = 0. if old is None else rho / dt; fr = np.ones(n2 + nU, bool); fr[n2:] = False; out = {}; info = dict(n=0, pts=len(W), steps=[], stop=[], rows=[])
    e = np.eye(nU); mo = [n0 + 4 * i + j for i in range(nr) for j in range(3)]; new = e[:, mo] - e[:, :3 * nr]; L = e[:, mo] + e[:, :3 * nr]; Fr = np.c_[new, e[:, [n0 + 4 * i_ + 3 for i_ in range(nr)]]]      # L: the body's velocity, whichever lift carries it
    Bp = sp.hstack([B, sp.csr_matrix((B.shape[0], nU - n0))], format='csr'); one = np.tile([1., 0., 0.], pb.nr)
    want_h = old is None or 'h' in old
    if want_h: Bh, Uh, bh = filmx.film_rows(o, pb, filmx.local_xy(o, pb, g, filmx.gap_and_slope(o.F)[0])[0]); Uh[:, n0:] = 0; kap = opt['mu'] * filmx.kappa(o.F, opt['h']); TT = np.zeros((4, 4)); TT[np.ix_([0, 3], [0, 3])] = 1.
    for B, bas, arms in ((Bp, o.r[2], ('a', 'd')), ((sp.diags(1 - one) @ sp.hstack([Bw, sp.csr_matrix(Uw)], format='csr') + sp.diags(one) @ Bp).tocsr(), bw, ('m',)), ((sp.diags(1 - one) @ sp.hstack([Bh, sp.csr_matrix(Uh)], format='csr') + sp.diags(one) @ Bp).tocsr() if want_h else None, None, ('h',))):
        if old is not None: arms = tuple(v for v in arms if v in old)
        if not arms: continue
        hx = arms == ('h',); Cr = np.zeros((n2 + nU, 0)) if hx else ring_rows(q.fl, o, W, X, n2, n0, nU, bas); k = Cr.shape[1]; na = len(arms); el = cell_elements(o, r + 0 * W, M.dev(opt['mu'] + 0 * W) + (kap[:, None, None] * TT if hx else 0.)); T_, m, rl = M.o_metric(B, None, rowdiag(el[0], n2 + nU), fr); B = T_ @ B; S = System(None, B, m, free=fr, rows=el); S.xr = cell_centres(tr, leaf_of(o))
        a0 = np.zeros((n2 + nU, nU)); a0[n2:] = e; hist = np.zeros((n2 + nU, na))
        if old is not None:
            for i, v in enumerate(arms): hist[:, i] = o.tval(r * u_old[v])
        size = np.r_[np.zeros(nU), np.ones(k), np.zeros(na)]; f = np.zeros((n2 + nU, nU + k + na)); f[:n2, nU:nU + k] = Cr[:n2]; f[:, nU + k:] = hist
        a, p = S.spd(np.zeros((B.shape[0], nU + k + na)), np.c_[a0, np.zeros((n2 + nU, k + na))], f, r=opt['r'], stop=opt['stop'], rows=el, unit=size)
        K = -S.react[n2:, :nU]; K = .5 * (K + K.T); gh = -S.react[n2:, nU + k:]; V, Z, Vh = Cr.T @ a[:, :nU], Cr.T @ a[:, nU:nU + k], Cr.T @ a[:, nU + k:]; Z = .5 * (Z + Z.T)
        for i, v in enumerate(arms):
            rw = v != 'a'; E = Fr if rw else np.zeros((nU, 0)); Kt, gt = K, gh[:, i]
            if k and rw: iZ = np.linalg.solve(Z, np.c_[V, Vh[:, i]]); Kt = K + V.T @ iZ[:, :-1]; gt = gt + V.T @ iZ[:, -1]
            F_ = E; c0 = np.zeros(nU); c0[:n0] = U; Kf = Kt; load = -gt
            if free is not None:                                             # the body's velocity is an unknown of the same step
                MB, fo, Uo = free; c0[:3 * nr] = 0; F_ = np.c_[e[:, :3 * nr], E]; Kf = Kt.copy(); Kf += L @ MB @ L.T / dt; load = load + L @ (fo + MB @ Uo[v] / dt)
            A = F_.T @ Kf @ F_; sc = 1 / np.sqrt(np.diag(F_.T @ raw @ F_)); c = c0 + F_ @ (sc * np.linalg.solve(A * sc[:, None] * sc, sc * (F_.T @ (load - Kf @ c0)))) if F_.shape[1] else c0
            mu_ = -np.linalg.solve(Z, V @ c + Vh[:, i]) if k and rw else np.zeros(k); vec = a[:, :nU] @ c + a[:, nU:nU + k] @ mu_ + a[:, nU + k + i]; res = Kt @ c + gt
            out[v] = dict(vec=vec, F=res[:3 * nr], U=L.T @ c); info['rows'].append(float(abs(B @ vec).max() / max(np.sqrt(abs(c @ Kt @ c)), 1e-300)))
        info['steps'].append(int(S.iters)); info['stop'].append(bool(S.ok)); info['n'] = len(S.i); S.free()
    return out, info


def carry(s, q, old, X, n2, n0):
    """velocity of the last step (arms: vectors over its own functions) at the points X"""
    keep = s.body; s.body = q.body; mt = q.g.mat(X); mt = np.where(mt == -2, -9, mt); T = q.fl.lift(X)[0]; T[mt >= 0] = 0.; out = {}
    for v, a in old.items(): out[v] = s.at(q.tr, q.g, X, a[:n2 + n0], mat=mt) + T @ a[n2 + n0:]
    s.body = keep; return out


def run(A):
    SP.WAY, SP.ARM, SP.ZERO, SP.FILMQ, SP.HOOK = (4, 3, 1), 'B0', 1, 1, None; opt = {**OPT, 'h': A['h']}; R = 6.; kind = A['kind']; h = A['h']; s = M.Scene(cases.build(dict(kind=kind, gap=A['g0'])), (A['x'] / h, A['y'] / h, 0.), opt); B0 = [dict(b) for b in s.body]; f = s.f; nr = s.nr; dt, rho = A['dt'], A['rho']; rec = dict(A=A, t=[], gap={v: [] for v in ARMS}, F={v: [] for v in ARMS}, U={v: [] for v in ARMS}, S={v: [] for v in ARMS}, info=[])
    dirn = np.array([1., 0.]) if A['case'] == 'slide' else np.array([0., -1.])
    way = [1., -1.] if A['case'] == 'close' else [1.] * nr              # close: two bodies come together, each at speed V
    if A['case'] == 'close': dirn = np.array([1., 0.])
    def put(d):
        s.body = [dict(b) for b in B0]
        for i, k in enumerate(s.rigid): b = B0[k]; m_ = way[i] * f.v(d); s.body[k] = dict(b, curves=[G.move(q, b['c'], b['c'] + m_, 0.) for q in b['curves']], c=b['c'] + m_)
    sel = [A['only']] if A['only'] else list(ARMS)
    for lane in ([(v,) for v in sel] if A['case'] == 'fall' else [tuple(sel)]):                 # bodies that move by themselves part ways: one lane an arm
        d = np.zeros(2); put(d); q = frame(s, opt, None); U = np.zeros(3 * nr + 1); U[-1] = 1.; 
        for i in range(nr): U[3 * i:3 * i + 2] = 0 if A['case'] == 'fall' else 0. if A['case'] == 'osc' else way[i] * f.v(A['V'] * dirn)
        out, inf = step(s, opt, q, None, rho, dt, U); out = {v: out[v] for v in lane} if A['case'] != 'fall' else {lane[0]: out[lane[0]]}; old = {v: out[v]['vec'] for v in out}; Uo = {v: out[v]['U'] for v in out}
        MB = np.diag([A['mass'], A['mass'], A['mass'] * R * R / 2]); fo = np.r_[f.v(A['F'] * dirn), 0.]
        for n in range(1, A['n'] + 1):
            t0 = time.time(); d = d + (dt * f.w(Uo[lane[0]][:2]) if A['case'] == 'fall' else dt * A['V'] * dirn)
            if A['case'] == 'osc':                                           # gap from g0 to gm and back in time T, place and speed exact at the step's end
                th = 2 * np.pi * n * dt / A['T']; amp = .5 * (A['g0'] - A['gm']); d = np.array([0., -amp * (1 - np.cos(th))]); U[:2] = f.v(np.array([0., -amp * 2 * np.pi / A['T'] * np.sin(th)]))
            g = A['g0'] + (d[1] if A['case'] != 'close' else -2 * d[0])
            if g <= 0: rec['hit'] = rec.get('hit', []) + [(lane[0], n)]; break
            put(d); qn = frame(s, opt, q); n0 = 3 * nr + 1; n2 = 2 * qn.tr.n; assert qn.tr.n == q.tr.n; u = carry(s, q, old, qn.o.X, n2, n0)
            out, inf = step(s, opt, qn, old, rho, dt, U, (MB, fo, Uo) if A['case'] == 'fall' else None, u)
            old = {v: out[v]['vec'] for v in out}; Uo = {v: out[v]['U'] for v in out}; q = qn; inf['s'] = round(time.time() - t0, 1); rec['info'].append(inf)
            for v in lane:
                rec['gap'][v].append(g); rec['F'][v].append([*f.w(out[v]['F'][:2]).tolist(), float(out[v]['F'][2])]); rec['U'][v].append([*f.w(out[v]['U'][:2]).tolist(), float(out[v]['U'][2])])
            print(lane, n, '%.5g' % g, {v: (np.round(rec['F'][v][-1][:2], 3).tolist(), np.round(rec['U'][v][-1][:2], 5).tolist()) for v in lane}, inf, flush=True)
    return rec


if __name__ == '__main__':
    A = dict(case='press', kind='cyl', h=1., dt=.05, n=40, g0=2.001, V=1., rho=1., F=1000., mass=300., x=.21, y=.37, only='', T=2., gm=.01)
    for a in sys.argv[2:]: k, v = a.split('='); assert k in A, k; A[k] = type(A[k])(v)
    json.dump(run(A), open(sys.argv[1], 'w'))
