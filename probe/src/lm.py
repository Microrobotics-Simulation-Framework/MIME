import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
sys.path.insert(0, H)
import numpy as np, cases25 as C, space as Sp, model as M
if 'case=none' in sys.argv:
    import types
    motion = types.ModuleType('motion')
    org = __import__('importlib.util', fromlist=['x']).find_spec('motion').origin
    src = open(org).read()
    q = src.replace('float(Un[2])', '0.')
    assert q != src
    exec(compile(q, org, 'exec'), motion.__dict__)
    sys.modules['motion'] = motion
else:
    import motion
import soft
out = sys.argv[1]
own = dict(light=0, om0=0.0, band=1.5, zero=1, case='disc', dt=0.04, h=1.0, kmax=2, ox=0.31, oy=0.17, oa=0.4, T=0.0, plant=0.0, secs=0.0, load='', save='', n=0, pc=2, fc=0, ng=8, rhob=3.0, V=3.0, direct=1, transport=1, qtol=1e-06, probe=0.0, scale=1.0, mu=1.0)
for a in sys.argv[2:]:
    k, v = a.split('=')
    own[k] = type(own[k])(float(v)) if isinstance(own[k], (int, float)) else v
Sp.PIECE, Sp.FACE = (own['pc'], own['fc'])
motion.LIGHT = int(own['light'])
import mapj
mapj.BAND, mapj.ZERO = (float(own['band']), int(own['zero']))
pi = np.pi
name = own['case']
rho = 1.0
import cs
c = dict(cs.mk(own), eq='ns', rho=rho, dt=own['dt'], letter='', motions={'-': {}})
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
    if own['probe'] and len(X) and (k.get('mat') is not None) and (np.asarray(k['mat']) == -1).all() and (np.abs(r).max() > own['probe']):
        j = int(np.abs(r).max(1).argmax())
        o1 = _ops(s, tree, g, X[j:j + 1], mat=np.array([-1]))
        D = np.asarray(o1.D)
        c1 = np.r_[a[D], a[D + o1.n]]
        cell = tuple((int(v) for v in (tree.lev[o1.gl[0]], *tree.ij[o1.gl[0]])))
        H_ = tree.h / 2.0 ** cell[0]
        ar = [v for q, v in S['last'][0].items() if q[:3] == cell]
        d = g_dist(g, X[j])
        S['ext'] = dict(r=float(np.abs(r).max()), cell=cell, area=ar, H=H_, coef=float(np.abs(c1).max()), depth=float(d), inside=int(g.mat(X[j:j + 1])[0]), Phi=float(g.fields(X[j:j + 1], np.array([-1]))[0][0]), n=int((np.abs(r).max(1) > own['probe']).sum()))
    return r
_ops = M.Scene.ops
import geo

def g_dist(g, x):
    return min((geo.dist1(p, x[0], x[1])[0] for p in g.P if p[1] == 0))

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
    S['ext'] = None
    S['at'], S['sw'] = ([], [])
    u = o.val(a)
    r = _tr(s, tree, g, o, a, rho_, dt, fixed, opt, info, ends)
    v = o.val(r)
    q = a[-o.nU:]
    S['t'] = dict(E0=en(o.W, u), P0=mom(o.W, o.X, u), E1=en(o.W, v), P1=mom(o.W, o.X, v), Uo=q.copy(), U1=r[-o.nU:].copy(), um=float(np.abs(u).max()), tx=float(dt * rho_ * (o.W @ (0.5 * (v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0])))))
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
    row = dict(E=[t['E0'] + xt(t['Uo']), t['E1'] + xt(t['Uo']), e2 + xt(t['Uo']), E3 + xt(U)], D=dt * D, tx=t['tx'], ext=S.get('ext'), P=[t['P0'], t['P1'], p2.tolist(), mom(o.W, o.X, u)], U=U[:k3].tolist(), Uo=t['Uo'][:k3].tolist(), U1=t['U1'][:k3].tolist(), MX=np.diag(MX)[:k3].tolist(), R=R[:k3].tolist(), Wd=Wd, Wf=float(dt * U[:2] @ FO) if FO is not None and (not c.get('pose')) else 0.0, load=float(a @ load) * dt, dsw=dsw, du=float(np.sqrt(max(0.0, o.W @ ((u - up) ** 2).sum(1)))), birth=birth, death=death, lev=lev, blev=born_lev, small=min(P.values()), div=[float(np.abs(v[0::3]).max()), float(v[0::3].sum())], res=z['res'], n=z['n'], np=len(P), cpu=time.process_time(), area=float(o.W[fl].sum()), tot=float(o.W.sum()), um=float(np.abs(u).max()))
    if own['plant']:
        row['bad'] = float(own['plant'] * bool(birth))
    S['last'] = (P, lf)
    LOG.append(row)
    return (a, p, z)
motion.transport, motion.implicit = (transport, implicit)
kw = dict(h=own['h'], K_max=own['kmax'], ng=own['ng'], direct=own['direct'], qtol=own['qtol'], transport=own['transport'], scale=own['scale'], arm='N0', mu=own['mu'])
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
json.dump(dict(own=own, rec=r, log=LOG, led=motion.LEDGER), open(out, 'w'))
print(os.path.basename(out), rec['steps'], 'of', steps, 'ok', rec['stop_reached'], 'lev', rec['levels'], 'n', rec['unknowns'], round(time.time() - t0), 's', rec['peak_GB'], 'GB', flush=True)
