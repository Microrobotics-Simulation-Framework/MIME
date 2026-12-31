"""det.py: one-body fade form, march of two.py with switches and a look inside each step.
python det.py SCENE cell dt [T=] [adv=ext|old|zero|own] [nq=2] [film=1] [tip=] [gp=] [L=8x6] [th=] [stop=] [name=]"""
import sys, json, time, resource, numpy as np, scipy.sparse as sp
from two import *; from run9 import form; import jscn, scene9, rule
GRAB = None; PLANT = None
def factor(A, sym=True):
    """two.py's direct solve, for one or many right sides"""
    g = np.real(A.diagonal()); n = len(g); k = np.flatnonzero(g > 0); A = A[k][:, k] if len(k) < n else A; d = g[k]**-.5; B = (sp.diags(d) @ A @ sp.diags(d)).tocsc(); F = sla.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)) if sym else sla.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.1)
    def go(b): e = d if b.ndim == 1 else d[:, None]; x = np.zeros((n,) + b.shape[1:]); x[k] = e * F.solve(e * b[k]); return x
    return go
def scene(name):
    """-> kind, make(cell, **k), room, rho, T, pose, rate"""
    if name.startswith(('glide', 'spin')): pt = 'HARD' if name[-1] == 'H' else 'FLAGSHIP'; m = scene9.march(name.rstrip('H'), pt); return ('disc' if 'disc' in name else 'box'), {}, (8, 6), scene9.POINT[pt], m['T'], m['pose'], m['rate']
    if name[0] == 'Q': d = json.load(open('ctl.json'))[name]; q0, V = np.array(d['q0'][0]), np.array(d['move']['V'][0]); return 'box', dict(box=tuple(d['bodies'][0]['box'])), tuple(d['room']), d['rho'], d['T'], lambda t: q0 + scene9.ramp(t)[0] * V, lambda t: scene9.ramp(t)[1] * V
    hard = name[-1] == 'H'; d = jscn.load(name.rstrip('H'), hard); m = jscn.march(d); return ('disc', dict(R=d['R'])) + (tuple(int(v) for v in m['room']), d['rho'], m['T'], m['pose'], m['rate']) if 'R' in d else ('box', dict(box=(d['A'], d['H']))) + (tuple(int(v) for v in m['room']), d['rho'], m['T'], m['pose'], m['rate'])
def build(kind, cell, L, rho, Bw, kw): return form(kind, cell, L=L, rho=rho, rb=0., **kw) if Bw == 2 else (Two if kind == 'disc' else Box)(L=L, H=cell, D=Bw * cell + .4, B=Bw, rho=rho, rb=0., **{**dict(h0=.003, g=.8), **kw})
def speed(s, c, z):
    """points, weights and speeds of the coefficients z at pose c"""
    X, Y, W, U, V_ = [], [], [], [], []
    for (i, F, w), (x, y) in zip(s.rows(c), s.xy): X.append(x); Y.append(y); W.append(w); U.append((z[i] * F[1]).sum(1)); V_.append(-(z[i] * F[0]).sum(1))
    return [np.concatenate(v) for v in (X, Y, W, U, V_)]
def look(s, c, m0, mq, m1, dz, zb, k=3):
    """where the start jump's energy sits (body's axes; share within half a unit of the peak), and the room functions whose own energy moved most"""
    x, y, w, u, v = speed(s, c, dz); e = s.rho * w * (u * u + v * v) / 2; E = e.sum(); H = s.H; k2 = (np.floor(x / H) + 1000 * np.floor(y / H)).astype(int); un, inv = np.unique(k2, return_inverse=True); S = np.bincount(inv, e); j = np.argsort(-S)[:3]; ca, sa = np.cos(c[2]), np.sin(c[2]); r = []
    for i in j: X, Y = (un[i] % 1000 + .5) * H, (un[i] // 1000 + .5) * H; r.append('(%.2f,%.2f) %d%%' % (ca * (X - c[0]) + sa * (Y - c[1]), -sa * (X - c[0]) + ca * (Y - c[1]), 100 * S[i] / max(E, 1e-300)))
    a = np.arange(4 + s.nb, s.N); g = zb[a]**2 * m1[a] / 2; o = a[np.argsort(-g)[:k]]; t = []
    for q in o: n = q - 4 - s.nb; t.append('room(%.2f,%.2f) e%.1e m%.0e>%s>%.0e' % ((s.X.lo[s.ri[n]] + s.X.hi[s.ri[n]]) / 2 - c[0], (s.Y.lo[s.rj[n]] + s.Y.hi[s.rj[n]]) / 2 - c[1], zb[q]**2 * m1[q] / 2, m0[q], '/'.join('%.0e' % v[q] for v in mq), m1[q]))
    mm = max((m1[a] / np.maximum(m0[a], 1e-300))[m1[a] > 1e-8 * m1.max()].max(), 0); return 'JUMP %s top speed %.2g | mass grows at most x%.1e | %s' % (' '.join(r), np.sqrt((u * u + v * v).max()), mm, ' ; '.join(t))
def carry(s, c, v, vel):
    """mass and rate-plus-carrying matrix at pose c, riding speed v, carried by the flow vel(x, y)"""
    M = N = 0; mk = lambda d, i: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (i.shape[0], s.N)); R = s.rows(c, v); XY = list(s.xy)
    for (i, F, w), (px, py) in zip(R, XY):
        fx, fy, xx, xy, yy, tx, ty = F; w = w[:, None]; wx, wy = mk(w * fx, i).T, mk(w * fy, i).T; M = M + s.rho * (wx @ mk(fx, i) + wy @ mk(fy, i)); ux, uy = [q[:, None] for q in vel(px, py)]
        N = N + s.rho * (wy @ mk(ty + ux * xy + uy * yy, i) + wx @ mk(tx + ux * xx + uy * xy, i))
    return M.tocsr(), None, N.tocsr()
def fetched(s, P, V, t0, t, c0, x):
    """the flow of the amounts x at pose c0, time t0, carried along the fade's frame to time t"""
    def vel(px, py): ox, oy, dv, an = rule.back(s, P, V, t0, t, px, py); u = rule.field(s, c0, x, ox, oy); C, S = np.cos(an), np.sin(an); g = np.exp(-dv / 2); return g * (C * u[0] - S * u[1]), g * (S * u[0] + C * u[1])
    return vel
def weak(s, L):
    """the water's own step matrices of each grid's table alone, unweighted over its whole grid: mass, viscous. The room's by one-way sums, the body's at a place where its grid is clear of the walls"""
    def one(S):
        g, w = GX[6]; h = np.diff(S.b); x = (S.b[:-1, None] + h[:, None] * (g + 1) / 2).ravel(); w = (h[:, None] * w / 2).ravel(); i, a, b, c = S(x); D = [sp.csr_matrix((v.ravel(), i.ravel(), np.arange(0, i.size + 1, 4)), (len(x), S.n)) for v in (a, b, c)]; W = sp.diags(w); return lambda p, q: D[p].T @ W @ D[q]
    X, Y = one(s.X), one(s.Y); k = sp.kron; m = s.rho * (k(X(1, 1), Y(0, 0)) + k(X(0, 0), Y(1, 1))); v = s.nu * (k(X(2, 2), Y(0, 0)) + k(X(0, 0), Y(2, 2)) - k(X(2, 0), Y(0, 2)) - k(X(0, 2), Y(2, 0)) + 4 * k(X(1, 1), Y(1, 1)))
    sh, fi = s.shape, s.films; s.films = lambda c: []
    def flat(c, r): o = sh(c, r); return (*o[:4], 0 * o[4] + 1, [0 * q for q in o[5]], o[6])
    s.shape = flat; Mb, Kb = s.mats(np.array([L[0] / 2, L[1] / 2, 0.])); s.shape, s.films = sh, fi; n = 4 + s.nb; return sp.block_diag([Mb[:n, :n], m]).tocsr(), sp.block_diag([Kb[:n, :n], v]).tocsr()
def asleep(s, m, z): v = z[4 + s.nb:]; q = m[4 + s.nb:]; k = (q < 1e-3 * q.max()) & ~s.wall; return float(abs(v[k]).max() / s.H) if k.any() else 0.      # largest amount of a hidden room function, as a speed
def march(s, dt, T, pose, rate, adv='ext', nq=2, say=1, stop=1e3, grab=None, dec=True, wk=None):
    P = lambda t: np.array(pose(t), float); V = lambda t: np.array(rate(t), float); c = P(0.); x = np.zeros(s.N); q = V(0.); x[:3] = turn(q, -c[2]); act = s.lists(c)[0]; M0 = s.mats(c)[0]; xo = x; out = []; dot = lambda M, a: a @ (M @ a) / 2; g, gw = GX[nq]; g, gw = (g + 1) / 2, gw / 2; Mw, Kw = wk or (0 * M0, 0 * M0); M0 = M0 + Mw
    for n in range(1, round(T / dt) + 1):
        t = n * dt; c1 = P(t); M1, K1 = s.mats(c1); M1, K1 = M1 + Mw, K1 + Kw; new = s.lists(c1)[0]; both = np.union1d(act, new); A = [[M0 / 2, 0], [0, M1 / 2]]; mq = []; shown = []; xs = x
        if adv.startswith('awake'): m0 = M0.diagonal(); tau = float(adv[5:] or 1e-3); xs = np.where((np.arange(s.N) >= 4 + s.nb) & (m0 < tau * m0[4 + s.nb:].max()), 0, x); xo = np.where(xs == 0, 0, xo)
        for u, w in zip(g, gw):
            xa = xs + u * (xs - xo) * (adv[:3] in ('ext', 'awa') and n > 1) if adv != 'zero' else 0 * x; cu, vu = P(t - dt + u * dt), V(t - dt + u * dt)
            Mq, _, N = s.mats(cu, xa, vu) if adv != 'field' else carry(s, cu, vu, fetched(s, P, V, t - dt, t - dt + u * dt, c, x)); shown.append(dot(Mq, x)); Mq = Mq + Mw; S = dt * w * (N - N.T) / 2; p = (1 - u, u); mq.append(Mq.diagonal())
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq * w / 2
        A = sp.bmat(A, format='csr'); f = both[3:]; F = np.r_[f, f + s.N]; go = factor(A[F][:, F], False); told = np.zeros(2 * s.N); told[:3], told[s.N:s.N + 3] = turn(q, -c[2]), turn(q, -c1[2]); b0 = np.r_[M0 @ x, np.zeros(s.N)]
        y = told.copy(); y[F] = go((b0 - A @ told)[F]); a, b = y[:s.N], y[s.N:]; R = A @ y - b0; Ra, Rb = R[:3], R[s.N:s.N + 3]
        if dec: h = np.zeros(2 * s.N); h[F] = go(b0[F]); Eh, Ed = dot(M1, h[s.N:]), dot(M1, b - h[s.N:])
        else: Eh = Ed = np.nan
        q1 = V(t); r = M1 @ b; z = np.zeros(s.N); z[:3] = turn(q1, -c1[2]); B = M1 + dt * K1; k = new[3:]; z[k] = factor(B[k][:, k])((r - B @ z)[k]); R2 = (B @ z - r)[:3]; l1, l2 = dot(M0, a - x), dot(M1, z - b); D = dt * z @ (K1 @ z)
        E0, Eb, E1 = dot(M0, x), dot(M1, b), dot(M1, z); W = Ra @ a[:3] + Rb @ b[:3] + R2 @ z[:3]; force = (turn(Ra, c[2]) + turn(Rb + R2, c1[2])) / dt
        if PLANT and n == PLANT[0]:                # a hidden room function gets an amount that adds a given share of the flow's energy
            md = M1.diagonal(); m2 = s.mats(P(t + dt))[0].diagonal() + Mw.diagonal(); j = 4 + s.nb + np.flatnonzero((md[4 + s.nb:] > 0) & ~s.wall); j = j[np.argmax(m2[j] / md[j])]; print('its mass grows x %.3g in the next step' % (m2[j] / md[j])); am = np.sqrt(2 * PLANT[1] * E1 / md[j]); print('planted: function', j, 'mass', md[j], 'amount as a speed %.3g' % (am / s.H)); z = z.copy(); z[j] += am
        out.append(dict(t=t, F=force.tolist(), E=[E0, Eb, E1], Eh=Eh, Ed=Ed, l1=float(l1), asleep=asleep(s, M1.diagonal(), z), shown=shown + [dot(M1, x)],  W=W, book=E1 - E0 + D + l1 + l2 - W, born=len(set(new) - set(act)), dropped=len(set(act) - set(new))))
        if grab: grab(locals())
        if say: print('t %.4f F %s E0 %.3f Eb %.3g E1 %.3g shown %s asleep %.2g | old %.3g told %.3g l1 %.1e l2 %.1e born %d | %s' % (t, np.array2string(force, precision=3), E0, Eb, E1, '/'.join('%.4g' % (v / max(E0, 1e-300)) for v in out[-1]['shown']), out[-1]['asleep'], Eh, Ed, l1, l2, out[-1]['born'], look(s, c, M0.diagonal(), mq, M1.diagonal(), a - x, b - a) if say > 1 else ''), flush=True)
        xo, x, c, act, M0, q = x, z, c1, new, M1, q1
        if not np.isfinite(E1) or E1 > stop: print('STOP at t %.4f' % t); break
    return out
def main(a):
    o = dict(v.split('=') for v in a[3:]); name, cell, dt = a[0], float(a[1]), float(a[2]); kind, kw, L, rho, T, pose, rate = scene(name); t0 = time.time()
    if 'L' in o: L2 = tuple(float(v) for v in o['L'].split('x')); sh = np.array([(L2[0] - L[0]) / 2, (L2[1] - L[1]) / 2, 0]); L = L2; p0 = pose; pose = lambda t: p0(t) + sh
    kw.update({k: float(o[k]) for k in ('tip', 'h0', 'g') if k in o}); kw.update({k: int(o[k]) for k in ('gp', 'gr', 'gt') if k in o}); Bw = float(o.get('B', 2)); s = build(kind, cell, L, rho, Bw, kw)
    if o.get('film') == '0': s.films = lambda c: []
    if 'plant' in o: global PLANT; PLANT = (int(o['plant'].split(',')[0]), float(o['plant'].split(',')[1]))
    e = float(o.get('weak', 0)); wk = None
    if e: wk = tuple(e * m for m in weak(s, L)); s.alive = lambda c: np.ones(s.nr, bool)
    O = march(s, dt, float(o.get('T', T)), pose, rate, o.get('adv', 'ext'), int(o.get('nq', 2)), int(o.get('say', 2)), float(o.get('stop', 1e3)), wk=wk, grab=GRAB)
    print('## ' + ' '.join(a), '| E end %.3g, largest step of E %.3g' % (O[-1]['E'][2], max(abs(r['E'][2] - r['E'][0]) for r in O)), '| n', len(s.lists(pose(0.))[0]), 'sec %.0f GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)); json.dump(O, open('out/%s.json' % '_'.join(a).replace('=', '').replace('.', 'p'), 'w'))
if __name__ == '__main__': import os; os.makedirs('out', exist_ok=True); main(sys.argv[1:])
