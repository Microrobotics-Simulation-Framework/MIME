"""proj.py: another program's flow at one moment, put on the cube's grid (least squares in the moving energy, told speeds held), then steps from it. 'flow': a module with speed(x, y, z) -> (n, 3)"""
import numpy as np, json, sys, importlib, time
from c3d import *
import c3d
def load(s, g, f, take=None):
    """rho x integral of (each amount's flow) . f, in pieces' order of Cube.sums; also rho/2 integral f.f"""
    b = np.zeros(s.n + 1); nst = len(g['st']); cells = [np.diff(k) for k in s.kn]; lg, wg = np.polynomial.legendre.leggauss(4); lg = (lg + 1)/2; wg = wg/2; hx = np.array([(a, c, d) for a in lg for c in lg for d in lg]); hw = np.array([a*c*d for a in wg for c in wg for d in wg]); cap = 4096; BU = np.zeros((cap, 3, 310)); BS = np.zeros((cap, 5, 310)); BA = np.zeros((cap, 3, 310)); RT = g['R'].T.copy(); turned = bool(abs(g['R'] - I3).max() > 1e-15); assert not turned; zero = np.zeros((12, 20, 28)); za = np.zeros((12, 4, 4)); E = 0.; vol = 0.; st = []
    for q in range(len(g['KK'])):
        k = g['KK'][q]; t = k[0]
        if q < nst:
            a0, b0 = g['st'][q], g['en'][q]; cq = g['Q'][a0:b0]; xs, ws, us = [], [], []
            for v in np.unique(cq): j = a0 + np.flatnonzero(cq == v); lam, wl = s.rul[v]; xs.append((lam @ g['X'][j]).reshape(-1, 3)); ws.append((g['vol'][j, None]*wl).ravel()); us.append(np.repeat(g['K'][j, 1], len(wl)))
            xs, ws, us = np.concatenate(xs), np.concatenate(ws), np.concatenate(us)
        else: lo = np.array([s.kn[d][k[2 + d]] for d in range(3)]); hh = np.array([cells[d][k[2 + d]] for d in range(3)]); xs = lo + hx*hh; ws = hw*hh.prod(); us = np.zeros(64, int)
        st.append((xs, ws, us))
    X = np.concatenate([a[0] for a in st]); F = f(X); i = 0
    for q, (xs, ws, us) in enumerate(st):
        k = g['KK'][q]; t = k[0]; L = g['L'][q] if t >= 0 else g['L'][q][112:304]; m = len(L); x0 = np.array([s.kn[d][k[2 + d]] for d in range(3)]); cell = np.array([cells[d][k[2 + d]] for d in range(3)]); u = F[i:i + len(xs)]; i += len(xs); E += .5*s.rho*(ws*(u**2).sum(1)).sum(); vol += ws.sum()
        for p in range(0, len(xs), cap):
            x = xs[p:p + cap]; n = len(x); bu, bs, ba = (B[:n].reshape(n, B.shape[1], 310)[:, :, :m] for B in (BU, BS, BA)); w = np.sqrt(ws[p:p + cap])
            fill(x, w, t, us[p:p + cap], s.w.M[t] if t >= 0 else zero, s.w.Ai[t] if t >= 0 else za, s.S[0].C[k[2]], s.S[1].C[k[3]], s.S[2].C[k[4]], x0, cell, g['cen'], RT, turned, s.half, s.c, np.zeros(3), np.zeros(3), np.zeros(m), np.array([True, False, False]), False, bu, bs, ba)
            if take is not None: take(x, ws[p:p + cap], L, bu, n, m, w, u[p:p + cap]); continue
            np.add.at(b, L, s.rho*(bu.reshape(3*n, m).T @ (w[:, None]*u[p:p + cap]).ravel()))
    return b[:s.n], E, vol
BINS = ['ahead', 'beside, above, under', 'behind, within 1', 'behind, further']
def where(s, g, f, xs_, cen):
    """energy of (grid flow - given flow), by place round the cube and by distance from its skin, for each vector of amounts"""
    T = np.zeros((len(xs_), 4)); D = np.zeros((len(xs_), 5)); ed = [.05, .2, .5, 1.]; mom = np.zeros((len(xs_), 4)); o = []; old = np.add.at
    def take(x, w, L, B, n, m, sw, u):
        r = x - cen; d = np.maximum(np.abs(r) - s.half, 0); dist = np.sqrt((d**2).sum(1)); z = np.where(r[:, 0] > s.half[0], 0, np.where(r[:, 0] >= -s.half[0], 1, np.where(dist < 1, 2, 3))); q = np.searchsorted(ed, dist)
        for i, a in enumerate(xs_): e = (B.reshape(3*n, m) @ a[L]).reshape(n, 3)/sw[:, None] - u; E = .5*s.rho*w*(e**2).sum(1); T[i] += np.bincount(z, E, 4); D[i] += np.bincount(q, E, 5); mom[i] += np.bincount(z, s.rho*w*e[:, 0], 4)
    load(s, g, f, take); return s.fac*T, s.fac*D, s.fac*mom
def project(o, f, t, out):
    s = setup(o); N = s.N; cen = np.array(o['cen'], float) + np.array([float(way(t)), 0, 0]); g0 = s.pieces(np.array(o['cen'], float), I3); p0 = s.pattern([g0]); M, K = s.sums(g0, p0, (1, 1, 0)); wM, wK = hold(s, g0, p0, M, K, o['eps']); g = s.pieces(cen, I3); pat = s.pattern([g]); M, K = s.sums(g, pat, (1, 1, 0)); dg = pat[0][:-1]
    b, Ef, vol = load(s, g, f); Mw = M.copy(); Mw[dg] += wM; x = np.zeros(s.n); x[N] = o.get("told", 1.); r = b - symv(*pat, Mw, x, NP); F = Chol(pat, Mw, N); x[:N] = F.solve(r[:N]); x[:N] += F.solve((b - symv(*pat, Mw, x, NP))[:N]); F.free(); En = .5*x @ symv(*pat, M, x, NP); loss = x @ symv(*pat, K, x, NP); miss = En - b @ x + Ef
    print(json.dumps(dict(projected=t, unknowns=N, volume=s.fac*vol, E_flow=s.fac*Ef, E_grid=s.fac*En, loss_grid=s.fac*loss, miss_share=float(miss/Ef), rms_speed_miss=float(np.sqrt(abs(miss)/Ef)))), flush=True)
    if o.get('against'):
        z = np.load(o['against']); assert abs(int(z['k'])*json.loads(str(z['rows']))[-1]['t']/len(json.loads(str(z['rows']))) - t) < 1e-9; a = z['x0']; T, D, mm_ = where(s, g, f, [x, a], cen); dx = a - x
        print(json.dumps(dict(places=BINS, put_in=T[0].tolist(), march=T[1].tolist(), dist=['<.05', '<.2', '<.5', '<1', 'rest'], put_in_d=D[0].tolist(), march_d=D[1].tolist(), momentum_march=mm_[1].tolist(), momentum_put=mm_[0].tolist(), E_march=s.fac*.5*a @ symv(*pat, M, a, NP), march_minus_put=s.fac*.5*dx @ symv(*pat, M, dx, NP))), flush=True)
    np.savez(out, k=int(round(t/o['dt'])), x0=x, xm=x, rows='[]')
if __name__ == '__main__':
    o = json.loads(sys.argv[1]); fl = importlib.import_module(o.pop('flow')); t = o.pop('t'); project(dict(o), fl.speed, t, 'proj.npz'); o['resume'] = 'proj.npz'; o.pop('against', None); o.pop('told', None); march(o, o.pop('out', None))
