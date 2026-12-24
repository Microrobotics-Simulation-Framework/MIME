import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
import numpy as np, cases25 as C, motion, space as Sp
import soft
out = sys.argv[1]
kw = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}
own = dict(p=2, t0=1.215, dt=0.002, n=22, both=0, secs=0, win='', rules='', case='S6b.N0.1')
for k in own:
    own[k] = type(own[k])(float(kw.pop(k))) if k in kw and k not in ('case', 'win', 'rules') else kw.pop(k, own[k])
import re
arm = kw.pop('arm', 'N0')
opt = {k: float(v) for k, v in kw.items()}
LOG = []
last = {}
WIN = [tuple(map(float, w.split(':'))) for w in own['win'].split(',') if w]
CAP = {}
NOW = [0]
_imp = motion.implicit
_quad, _ops, _at, _tr = (Sp.quadrature, motion.Moving.ops, motion.Moving.at, motion.transport)

def quadrature(tree, g, tol, ng=6, extra=(), inside=False, **k):
    CAP['quad'] = (tree, g, extra, inside)
    return _quad(tree, g, tol, ng, extra=extra, inside=inside, **k)

def at(s, tree, g, X, a, **k):
    CAP['at'] = (s, tree, g, a, s.body, s.own)
    return _at(s, tree, g, X, a, **k)

def transport(s, tree, g, o, a, *r, **k):
    CAP['prev'] = CAP.pop('fine', None)
    CAP['tr'] = (s, tree, g, a, r, s.body, s.own)
    return _tr(s, tree, g, o, a, *r, **k)
Sp.quadrature = quadrature
motion.Moving.at = at
motion.transport = transport

def under(rule, tol, ng):
    x = rule[-1] == 'x'
    rule = rule.rstrip('x')
    Sp.XB = int(x)
    if rule == 'now':
        Sp.RULE = None
        return (tol, ng)
    if rule[0] == 't':
        e, o = rule[1:].split('o')
        Sp.RULE = None
        return (10.0 ** (-float(e)), int(o))
    k, d, o = re.match('k(\\d+)d([\\w.]+)o(\\d+)', rule).groups()
    Sp.RULE = (int(k), float(d))
    return (0.0, int(o))

def other(rule, on, opt_):
    tree, g, extra, inside = CAP['quad']
    s, tro, go, ap, body, own_ = CAP['at']
    tol, ng = under(rule, opt_['qtol'], int(opt_['ng']))
    Z = _quad(tree, g, tol, ng, extra=extra, inside=inside)
    Sp.RULE = None
    Sp.XB = 0
    of = _ops(s, tree, g, *Z)
    of.free_faces = on.free_faces
    return (of, readold(of.X))

def readold(X, ap=None):
    s, tro, go, a, body, own_ = CAP['at']
    keep = (s.body, s.own)
    s.body, s.own = (body, own_)
    mt = go.mat(X)
    mt[mt == -2] = -9
    u = _at(s, tro, go, X, a if ap is None else ap, mat=mt)
    s.body, s.own = keep
    return u

def pieces(o, lab):
    q, inv, _, nr = o.r
    w = o.W[q]
    A = np.bincount(inv, w, nr)
    cell = np.empty(nr, np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    H_ = o.t.h / 2.0 ** o.t.lev[cell]
    return {(int(l), int(i), int(j)): float(a / b ** 2) for l, (i, j), a, b in zip(o.t.lev[cell], o.t.ij[cell], A, H_)}

def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    a, p, z = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, opt_, p0, old)
    P = pieces(o, lab)
    nU = o.nU
    row = dict(it=z['iters'], ok=z['ok'], least=z['least'], n=z['n'], np=len(P), small=sorted(P.values())[:3], R=z['react'][-nU:-1].tolist())
    if last:
        row['new'] = [[*k, P[k]] for k in P if k not in last['P']]
        row['gone'] = [[*k, last['P'][k]] for k in last['P'] if k not in P]
    B, m = (z['B'], z['m'])
    v = (B @ a - b).reshape(-1, 3)
    g = v / np.sqrt(m.reshape(-1, 3))
    j = np.argsort(-np.abs(g[:, 0]))[:3]
    A = list(P.values())
    row['div'] = [[float(g[i, 0]), A[i]] for i in j]
    if own['both']:
        a2, p2, z2 = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, dict(opt_, direct=1), None, old)
        row['Rd'] = z2['react'][-nU:-1].tolist()
        row['resd'] = z2['res']
        d = o.val(a) - o.val(a2)
        row['du'] = float(np.sqrt(o.W @ (d ** 2).sum(1)))
    NOW[0] += 1
    te = own['t0'] + NOW[0] * own['dt']
    cnt = {(int(i), int(j)): int(k) for (i, j), k in zip(o.t.ij[o.gl], np.diff(o.gp))}
    if last:
        row['pts'] = [[*k, last['cnt'].get(k, 0), cnt[k]] for k in cnt if cnt[k] != last['cnt'].get(k, 0)]
    last['cnt'] = cnt
    if any((w0 - 1e-09 < te < w1 + 1e-09 for w0, w1 in WIN)):
        rho_dt = float(cm.max())
        V = {}
        E = {}
        zf = f

        def go_(o_, cm_, Cc, ins_, lab_, old_, rows=None):
            r0 = Sp.Ops.rows
            if rows is not None:
                o_.rows = lambda l: rows
            r = _imp(o_, cm_, Cc, ins_, MU, lab_, comp, f.copy(), b.copy(), a0.copy(), fr, dict(opt_, direct=1), None, old_)
            o_.__dict__.pop('rows', None)
            return r[2]['react'][-nU:-1].tolist()
        import scipy.sparse as sp
        K_ = list(P)
        far = int(np.argmax([np.hypot(k[1], k[2]) if abs(x - 1) < 1e-09 else 0 for k, x in zip(K_, A)]))
        cells = {}
        for name in own['rules'].split(','):
            of, uf = other(name, o, opt_)
            insf = of.mat >= 0
            labf = np.where(insf, -1, 0)
            Cf = motion.M.dev(np.where(insf, 0.0, opt_['mu']))
            cmf = np.full(len(of.W), rho_dt)
            Bf, mf = of.rows(labf)
            on_ = np.ones(len(mf))
            on_[3 * far] = 0
            V[name] = go_(of, cmf, Cf, insf, labf, (uf, old[1]))
            V[name + '-'] = go_(of, cmf, Cf, insf, labf, (uf, old[1]), ((sp.diags(on_) @ Bf).tocsr(), mf))
            e = np.asarray(Bf[::3].sum(0)).ravel()
            e[-nU:] = 0
            if not cells:
                B0 = Bf
            d = np.abs(Bf[::3] - B0[::3]).max(1).toarray().ravel()
            q = int(d.argmax())
            E[name] = [len(of.W), float(np.linalg.norm(e)), float(d[q]), list(K_[q])]
            cells[name] = 1
            del of, Bf
        row['V'] = V
        row['E'] = E
        row['te'] = te
    last['P'] = P
    LOG.append(row)
    return (a, p, z)
motion.implicit = implicit
c = dict(C.CASES[own['case']])
P0 = c['pose']
z = P0(own['t0'])
c.update(pose=lambda t: P0(own['t0'] + t), bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
t1 = time.time()
r = motion.run(c, C.poses('S6b.N0.1')[own['p']], dt=own['dt'], steps=own['n'], arm=arm, budget=own['secs'], **opt)[0]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(dict(own=own, arm=arm, opt=opt, t=[own['t0'] + v for v in r['t']], F=r['F'], T=r['T'], ok=r['stop_reached'], tres=r['transport_residual'], levels=r['levels'], log=LOG), open(out, 'w'))
print(os.path.basename(out), len(r['F']), 'steps ok', r['stop_reached'], round(time.time() - t1), 's', r['peak_GB'], 'GB')
