import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
sys.path.insert(0, H)
import numpy as np, cases25 as C, motion, space as Sp, model as M
import soft
out = sys.argv[1]
own = dict(case='disc', dt=0.04, h=1.0, kmax=2, ox=0.31, oy=0.17, oa=0.4, T=0.0, plant=0.0, secs=0.0, load='', save='', n=0, pc=2, fc=0, ng=8, rhob=3.0, V=3.0, direct=1, transport=1, qtol=1e-06)
for a in sys.argv[2:]:
    k, v = a.split('=')
    own[k] = type(own[k])(float(v)) if isinstance(own[k], (int, float)) else v
Sp.PIECE, Sp.FACE = (own['pc'], own['fc'])
pi = np.pi
name = own['case']
rho = 1.0

def oval(A, B, c, th):
    r = B * B / A * 1.1
    R = ((A - r) ** 2 + B * B - r * r) / (2 * (B - r))
    d = A - r
    e = R - B
    q = np.arctan2(e, d)
    return C.Curve([('a', (d, 0), r, -q, q), ('a', (0, -e), R, q, pi - q), ('a', (-d, 0), r, pi - q, pi + q), ('a', (0, e), R, pi + q, 2 * pi - q)], c, th)
SH = dict(disc=lambda c, th: C.disc(c, 2.5), box=lambda c, th: C.rectangle(2.0, 2.0, c, th), oval=lambda c, th: oval(3.0, 1.7, c, th))

def P_line(c0, d, L, T, turns=0.0, th0=0.3):
    return lambda t: C.path(min(t, T), c0, th0, d, 2 * L / T, turns, T)

def mk():
    k = name.split('.')
    s = SH.get(k[0])
    if k[1:] == ['line']:
        T, bx, f = (8.0, C.box(-12, 12, -8, 8), P_line((-5.6, -2.4), np.deg2rad(25), 12.0, 8.0))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['spin']:
        T, bx, f = (16.0, C.box(-8, 8, -7, 7), P_line((0.2, -0.1), 0.0, 0.0, 16.0, 6 * pi))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['wall']:
        T, bx, f = (8.0, C.box(-10, 10, 0, 10), P_line((-6.0, 2.6), 0.0, 12.0, 8.0))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['fall']:
        q = s((0.5, 6.5), 0.3)
        A = C._area(q)
        return dict(box=C.box(-7, 7, -11, 11), bodies=[C.free(q, own['rhob'], (0.0, -(own['rhob'] - 1) * A * 0.8 / abs(own['rhob'] - 1)))], T=16.0, V0=(0.0, 0.0), Om0=0.0, start_velocity=lambda x: 0 * x)
    if k[1:] == ['free']:
        q = s((-3.0, -1.5), 0.3)
        return dict(box=C.box(-9, 9, -7, 7), bodies=[C.free(q, own['rhob'])], T=8.0, V0=(own['V'], own['V'] / 2), Om0=0.8)
    if k == ['none']:

        def u0(x):
            x = np.asarray(x)
            X, Y = ((x[..., 0] + 9) / 18, (x[..., 1] + 7) / 14)
            f, g = (np.sin(pi * X) ** 2, np.sin(pi * Y) ** 2)
            return 20 * np.stack([f * pi / 14 * np.sin(2 * pi * Y), -g * pi / 18 * np.sin(2 * pi * X)], -1) * (1 + 0 * f[..., None])
        return dict(box=C.box(-9, 9, -7, 7), bodies=[], T=8.0, u0=u0)
    raise SystemExit(name)
c = dict(mk(), eq='ns', rho=rho, dt=own['dt'], letter='', motions={'-': {}})
T = own['T'] or c['T']
steps = int(round(T / own['dt']))
own['T'] = T
if not c['bodies']:
    motion.SKIP = 1
    own['fc'] = own['fc']
FO = None if not c['bodies'] or 'force' not in c['bodies'][0] else M.Frame((own['ox'] / own['h'], own['oy'] / own['h'], own['oa']), own['h']).v(c['bodies'][0]['force'])
LOG, S = ([], dict(at=[], sw=[], last=None))
if not c['bodies']:
    _w = M.Frame.w
    M.Frame.w = lambda f, v: _w(f, np.resize(np.r_[v, 0.0, 0.0], 2) if np.shape(v) == (1,) else v)
_at, _sw, _tr, _im = (M.Scene.at, Sp.swept, motion.transport, motion.implicit)

def at(s, tree, g, X, a, **k):
    r = _at(s, tree, g, X, a, **k)
    S['at'].append((X, r))
    return r

def swept(*a):
    X, W = _sw(*a)
    k = W != 0
    S['sw'].append((X[k], W[k]))
    return (X, W)
M.Scene.at = at
Sp.swept = swept

def mom(W, X, u):
    return [float(W @ u[:, 0]), float(W @ u[:, 1]), float(W @ (X[:, 0] * u[:, 1] - X[:, 1] * u[:, 0]))]

def en(W, u):
    return float(0.5 * W @ (u ** 2).sum(1))

def transport(s, tree, g, o, a, rho_, dt, fixed, opt, info, ends=()):
    if 'u0' in c and 't' not in S:
        lab = np.zeros(len(o.W), int)
        fr = np.ones(len(a), bool)
        fr[-1:] = False
        B, m = o.rows(lab)
        a0 = np.zeros(len(a))
        a0[-1] = 1.0
        a = _im(o, np.full(len(o.W), rho_), np.zeros((len(o.W), 4, 4)), np.zeros(len(o.W), bool), np.zeros((1, 1)), lab, None, np.zeros(len(a)), np.zeros(B.shape[0]), a0, fr, opt, old=(s.f.v(c['u0'](s.f.x(o.X))), np.zeros(1)))[0]
    S['at'], S['sw'] = ([], [])
    u = o.val(a)
    r = _tr(s, tree, g, o, a, rho_, dt, fixed, opt, info, ends)
    v = o.val(r)
    q = a[-o.nU:]
    S['t'] = dict(E0=en(o.W, u), P0=mom(o.W, o.X, u), E1=en(o.W, v), P1=mom(o.W, o.X, v), Uo=q.copy(), U1=r[-o.nU:].copy(), um=float(np.abs(u).max()))
    return r

def pieces(o):
    q, inv, _, nr = o.r
    w = o.W[q]
    A = np.bincount(inv, w, nr)
    cell = np.empty(nr, np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    H_ = o.t.h / 2.0 ** o.t.lev[cell]
    P, seen = ({}, {})
    for l, (i, j), a, b in zip(o.t.lev[cell], o.t.ij[cell], A, H_):
        k = (int(l), int(i), int(j))
        seen[k] = seen.get(k, -1) + 1
        P[*k, seen[k]] = float(a / b ** 2)
    return P

def leafs(t):
    f = t.leaf
    return {(int(l), int(i), int(j)) for l, (i, j) in zip(t.lev[f], t.ij[f])}

def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    if 't' not in S:
        r = _im(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0, old)
        S['last'] = (pieces(o), leafs(o.t))
        return r
    dt = own['dt']
    nU = o.nU
    k3 = nU - 1
    up = old[0]
    B, m = o.rows(lab)
    P = pieces(o)
    lf = leafs(o.t)
    P0, l0 = S['last'] or (P, lf)
    same = l0 & lf
    new = [k for k in P if k not in P0]
    gone = [k for k in P0 if k not in P]
    birth = [(*k, P[k]) for k in new if k[:3] in same]
    death = [(*k, P0[k]) for k in gone if k[:3] in same]
    lev = len(l0 ^ lf)
    born_lev = len(new) - len(birth)
    if own['plant'] and birth:
        up = up - np.array([own['plant'] / o.W.sum(), 0.0])
        old = (up, old[1])
    X = [o.X]
    W = [o.W]
    U2 = [up]
    e2 = en(o.W, up)
    p2 = np.array(mom(o.W, o.X, up))
    dsw = 0.0
    if len(S['at']) >= 3:
        Xs, Ws = (np.concatenate(z) for z in zip(*S['sw']))
        r1, r0 = (S['at'][-2][1], S['at'][-1][1])
        e2 += en(Ws, r1) - en(Ws, r0)
        p2 += np.array(mom(Ws, Xs, r1)) - np.array(mom(Ws, Xs, r0))
        dsw = float(np.abs(r1 - r0).max()) if len(Ws) else 0.0
    a, p, z = _im(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0, old)
    u = o.val(a)
    G = o.grad(a)
    fl = ~inside
    e = G + G.transpose(0, 2, 1)
    D = float(0.5 * (o.W[fl] @ (e[fl] ** 2).sum((1, 2))))
    U = a[-nU:]
    t = S['t']
    MX = MU * dt
    ex = lambda q, r: float(0.5 * q @ MX @ q)
    R = np.asarray(z['react'])[-nU:]
    load = f + o.tval(cm[:, None] * up)
    load[-nU:] += old[1]
    free = fr[-nU:]
    Wd = float(-dt * R[~free] @ U[~free]) if (~free).any() else 0.0
    v = B @ a
    E3 = en(o.W, u)
    xt = lambda q: ex(q, 0)
    row = dict(E=[t['E0'] + xt(t['Uo']), t['E1'] + xt(t['Uo']), e2 + xt(t['Uo']), E3 + xt(U)], D=dt * D, P=[t['P0'], t['P1'], p2.tolist(), mom(o.W, o.X, u)], U=U[:k3].tolist(), Uo=t['Uo'][:k3].tolist(), U1=t['U1'][:k3].tolist(), MX=np.diag(MX)[:k3].tolist(), R=R[:k3].tolist(), Wd=Wd, Wf=float(dt * U[:2] @ FO) if FO is not None and (not c.get('pose')) else 0.0, load=float(a @ load) * dt, dsw=dsw, du=float(np.sqrt(max(0.0, o.W @ ((u - up) ** 2).sum(1)))), birth=birth, death=death, lev=lev, blev=born_lev, small=min(P.values()), div=[float(np.abs(v[0::3]).max()), float(v[0::3].sum())], res=z['res'], n=z['n'], np=len(P), cpu=time.process_time(), area=float(o.W[fl].sum()), tot=float(o.W.sum()), um=float(np.abs(u).max()))
    if own['plant']:
        row['bad'] = float(own['plant'] * bool(birth))
    S['last'] = (P, lf)
    LOG.append(row)
    return (a, p, z)
motion.transport, motion.implicit = (transport, implicit)
kw = dict(h=own['h'], K_max=own['kmax'], ng=own['ng'], direct=own['direct'], qtol=own['qtol'], transport=own['transport'], arm='N0')
if own['secs']:
    kw['budget'] = own['secs']
if own['n']:
    kw['upto'] = own['n']
if own['load']:
    kw['load'] = own['load']
    S['last'] = ({}, set())
if own['save']:
    kw['save'] = own['save']
t0 = time.time()
rec = motion.run(c, (own['ox'] / own['h'], own['oy'] / own['h'], own['oa']), dt=own['dt'], steps=steps, **kw)[0]
r = {k: rec.get(k) for k in ('t', 'F', 'T', 'c', 'th', 'U', 'Om', 'E', 'stop_reached', 'levels', 'levels_least', 'unknowns', 'steps', 'transport_residual', 'transport_energy', 'residual', 'capped', 'seconds', 'peak_GB')}
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(dict(own=own, rec=r, log=LOG), open(out, 'w'))
print(os.path.basename(out), rec['steps'], 'of', steps, 'ok', rec['stop_reached'], 'lev', rec['levels'], 'n', rec['unknowns'], round(time.time() - t0), 's', rec['peak_GB'], 'GB', flush=True)
