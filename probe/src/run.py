"""run.py OUT.json shape=disc|box|corner k=0..4 origin=0.. t0= n= dt= [mu= rho= big= twin=1 plant= ng= every=]
One window of a prescribed path at lattice 1 / 2^k: the force at every step and the one-step kick of every new and dying piece."""
import sys, os, json, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np, scipy.sparse as sp
import cutk as C


def rot(P, a): c, s = np.cos(a), np.sin(a); return np.asarray(P, float) @ np.array([[c, s], [-s, c]])


SQ = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
ROOM = rot(4.5 * SQ, 0.19) + 0.0                              # a square room of side 9, turned
BOX = rot(1.5 * SQ, 0.19 + 0.47)                              # side 3, turned 0.47 against the room


def path(shape, t):
    """centre and velocity; smooth start and speed near 1. All bodies: a closed curve in the room's frame"""
    s = t - (1 - np.exp(-t / .5)) * .5; ds = 1 - np.exp(-t / .5)
    if shape == 'corner': c0, a, om, ph = (-1.75, -1.75), (.62, .62), (1.6, 1.6 * .618034), (0.3, 1.1)
    else: c0, a, om, ph = (.13, -.08), (1.45, 1.45), (.70, .70 * .618034), (0.4, 1.2)
    p = np.array([c0[i] + a[i] * np.sin(om[i] * s + ph[i]) for i in (0, 1)]); v = np.array([a[i] * om[i] * np.cos(om[i] * s + ph[i]) for i in (0, 1)]) * ds
    return rot(p, .19), rot(v, .19)


class Fac:
    """[[A, B'], [B, 0]] through the factor of [[A + r B'B, B'], [B, -e]], refined on the first"""
    def __init__(s, plain, aug, n, nv, r=20., e=1e-9):
        from pypardiso import PyPardisoSolver
        ip, ja, va = plain; U = sp.csr_matrix((va, ja, ip), (n, n)); s.F = U + sp.triu(U, 1).T; ip, ja, va = aug; va[ip[nv:n]] = -e; s.A = sp.csr_matrix((va, ja, ip), (n, n)); s.nv, s.r = nv, r; s.B = s.F[nv:, :nv]
        P = s.P = PyPardisoSolver(mtype=-2); P.set_iparm(1, 1); P.set_iparm(2, 2); P.set_iparm(8, 0); P.set_iparm(10, 13); P.set_iparm(11, 0); P.set_iparm(13, 0); P.set_iparm(21, 1); P.set_iparm(24, 0); P.factorize(s.A)
    def one(s, b):
        c = np.array(b, order='F'); c[:s.nv] += s.r * (s.B.T @ b[s.nv:]); return s.P.solve(s.A, c).reshape(b.shape)
    def __call__(s, b):
        x = s.one(b); m = np.abs(b).max(0)
        for s.its in range(1, 9):
            r = b - s.F @ x; s.res = float((np.abs(r).max(0) / m).max())
            if s.res < 1e-12 or s.its == 8: break
            x = x + s.one(r)
        return x
    def free(s): s.P.free_memory(everything=True)


class Run:
    def __init__(s, shape, k, org, mu=.1, rho=1., ng=7, nf=4, eps=1e-13, bits=0):
        s.eps, s.bits = eps, bool(bits)
        s.shape, s.k, s.h, s.mu, s.rho = shape, k, 1. / 2 ** k, mu, rho; s.kind = 0 if shape == 'disc' else 1; s.R = 1.5 if s.kind == 0 else 0.
        s.P = BOX if s.kind else np.zeros((1, 2)); s.tab, s.l0, s.dl = C.disc_table(1.5) if s.kind == 0 else (np.zeros((2, 2)), 0., 1.)
        lo = ROOM.min(0); sh = np.random.default_rng(1000 + org).random(2); s.org = np.floor(lo) - 1 + sh                              # the lattices of one origin are nested
        s.M = int(np.ceil((ROOM.max(0) - s.org).max())) * 2 ** k; s.X1, s.W1 = C.gl(nf); s.X2, s.W2 = C.gl(ng); s.X3, s.W3 = C.gl(8)
        s.V, s.U, s.c = None, np.zeros(2), path(shape, 0.)[0]
    def geo(s, c): return C.pieces(s.kind, s.P, s.R, ROOM, c[0], c[1], s.org[0], s.org[1], s.h, s.M, s.X3, s.W3, s.bits)
    def wet(s, cell, t):
        """does the cell hold fluid at time t"""
        c = path(s.shape, t)[0]; B = np.zeros(64); LB = np.zeros((64, 2), np.int64); IV = np.zeros((64, 3, 2, 2)); return C.strips(s.kind, s.P, s.R, ROOM, c[0], c[1], False, 0., 0., s.org[0] + (cell // s.M) * s.h, s.org[1] + (cell % s.M) * s.h, s.h, B, LB, IV, s.bits)[1] > 0
    def limit(s, cell, ta, tb, dl, check=0, plant=0.):
        """the kick at the event itself: one step from the present state (time ta) to just after the birth (just before the death), when the piece is still tiny"""
        a, b = ta, tb; w = s.wet(cell, tb)
        for _ in range(45):
            m = .5 * (a + b)
            if s.wet(cell, m) == w: b = m
            else: a = m
        te = b + dl if w else a - dl
        if te <= ta: te = ta + .5 * (a - ta) if not w else te
        o = s.step(te, te - ta, [(cell, 0)], check=check, plant=plant)[1][0]; return te - ta, o
    def corner(s, c, x):
        """distances to the nearest body corner and room corner, in cells"""
        b = np.hypot(*(c + s.P - x).T).min() / s.h if s.kind else 1e9; return float(b), float(np.hypot(*(ROOM - x).T).min() / s.h)
    def step(s, t, dt, ev=(), check=0, plant=0.):
        """one step to time t; ev: rows whose kick is wanted, (cell, label). Returns force, kicks"""
        c, U = path(s.shape, t); first = s.V is None; W = 2 * s.M + 1; nd = 2 * W * W; Vo = np.zeros(nd) if first else s.V
        A, nodes, Bm, BT, rc, rl, rar, e2, AT, f, TT, fT = C.assemble(s.kind, s.P, s.R, s.tab, s.l0, s.dl, ROOM, c, s.c, first, s.org[0], s.org[1], s.h, s.M, Vo, s.U, s.rho / dt, s.mu, s.X1, s.W1, s.X2, s.W2, s.kind == 0, s.eps, C.full_element(s.h, s.rho / dt, s.mu), s.bits)
        G = np.stack([2 * nodes, 2 * nodes + 1], 2).reshape(-1, 18); d = np.bincount(G.ravel(), np.einsum('eii->ei', A).ravel(), nd); on = d > 0; sc = np.where(on, 1 / np.sqrt(np.where(on, d, 1)), 0); act = np.where(on, np.cumsum(on) - 1, -1); nv = int(on.sum())
        rn = np.sqrt(np.einsum('zrp,zp->zr', Bm ** 2, sc[G[e2[rc]]] ** 2)).ravel(); ro = rn > 0
        full = np.flatnonzero(np.abs(rar - s.h ** 2) < 1e-9 * s.h ** 2); xc = s.org + s.h * (np.stack([rc // s.M, rc % s.M], 1) + .5); g0 = full[np.argmax(np.hypot(*(xc[full] - c).T))]; ro[3 * g0] = False
        def system(ro):
            ract = np.where(ro, nv + np.cumsum(ro) - 1, -1); sr = np.where(ro, 1 / np.where(rn > 0, rn, 1), 0); n = nv + int(ro.sum())
            F = Fac(C.saddle(A, nodes, Bm, rc, e2, act, sc, ract, sr, n), C.saddle(C.augment(A, Bm, rc, e2, sr, 20.), nodes, Bm, rc, e2, act, sc, ract, sr, n), n, nv)
            g = np.concatenate([(AT * sc[:, None])[on], (BT.reshape(-1, 2) * sr[:, None])[ro]]); b = np.concatenate([(f * sc)[on], np.zeros(n - nv)]) - g @ U; return F, ract, sr, g, b
        def force(x, g): return fT - TT @ U - g.T @ x
        F, ract, sr, g, b = system(ro); key = {(int(a), int(l)): 3 * i for i, (a, l) in enumerate(zip(rc, rl))}; rows = [ract[key[e]] if e in key else -1 for e in ev]; ok = [r for r in rows if r >= 0]
        E = np.zeros((len(b), len(ok))); E[ok, np.arange(len(ok))] = 1; x = F(np.column_stack([b] + ([g, E] if ok else []))); s.res = F.res; s.its = F.its; F0 = force(x[:, 0], g); out = []; m = 0
        for e, r in zip(ev, rows):
            if r < 0: out.append(None); continue
            D = -(x[r, 0] / x[r, 3 + m]) * x[r, 1:3]; o = dict(I=(D * dt).tolist(), miss=float(x[r, 0] / x[r, 3 + m] / np.where(True, sr[key[e]], 1)), area=float(rar[key[e] // 3] / s.h ** 2)); m += 1
            if plant:                                                                                    # a fixed impulse put in through the row's right side; solved and read again by the same formula
                z = x[r, 1:3]; b1 = b.copy(); b1[r] += np.sign(x[r, 0] / x[r, 2 + m]) * plant / (dt * np.hypot(*z)); y = F(b1[:, None])[:, 0]; o['Iplant'] = (-(y[r] / x[r, 2 + m]) * z * dt).tolist(); o['dFplant'] = ((force(y, g) - F0) * dt).tolist()
            if check:                                                                                    # the same step solved again, truly, with the row out; and with a planted impulse of known size through that row
                r2 = ro.copy(); r2[key[e]] = False; F2, _, _, g2, b2 = system(r2); y = F2(b2[:, None]); o['Itwin'] = ((F0 - force(y[:, 0], g2)) * dt).tolist(); o['restwin'] = F2.res; F2.free()
            out.append(o)
        if len(ok) > 1:
            Z = x[np.ix_(ok, range(3, 3 + len(ok)))]; s.joint = (-(np.linalg.solve(Z, x[ok, 0]) @ x[ok, 1:3]) * dt).tolist()
        else: s.joint = None
        v = np.zeros(nd); v[on] = x[:nv, 0] * sc[on]; F.free(); s.n = len(b); return F0, out, v, c, U
    def keep(s, v, c, U): s.V, s.c, s.U = v, c, U


def changes(C0, Q0, C1, Q1):
    """pieces of pose 1 that pose 0 has not: (cell, label, kind). A cell with more pieces: its smallest ones"""
    a, b = np.where(C0 < 0, 1, C0), np.where(C1 < 0, 1, C1); o = []
    for k in np.flatnonzero(b > a):
        for z in np.argsort(Q1[k, :b[k], 0])[:b[k] - a[k]]: o.append((int(k), int(z), 'new' if a[k] == 0 else 'split'))
    return o


def main(out, **kw):
    g = lambda k, d: type(d)(kw.get(k, d)); shape = kw['shape']; dt = g('dt', .00625); t0 = g('t0', 0.); n = g('n', 100); every = g('every', 1); dev = g('deaths', 0); dl = g('delta', 1e-3); stepped = g('stepped', 0); rg = np.random.default_rng(77 + g('origin', 0)); big = g('big', 16); chk = g('check', 0); pl = g('plant', 0.); lim = g('secs', 3300.); T0 = time.time()
    s = Run(shape, g('k', 0), g('origin', 0), mu=g('mu', .1), rho=g('rho', 1.), ng=g('ng', 7), eps=g('eps', 1e-13), bits=g('bits', 0)); lead = 16 * dt + 4 * 4 * dt; ts = []; tb = t0 - lead
    if tb > 0: m = int(np.ceil(tb / (big * dt) - 1e-9)); ts += [(tb * (i + 1) / m, tb / m) for i in range(m)]
    else: tb = 0.; lead = t0
    if lead > 16 * dt + 1e-12: m = int(round((lead - 16 * dt) / (4 * dt))) or 1; q = (lead - 16 * dt) / m; ts += [(tb + q * (i + 1), q) for i in range(m)]
    j = int(round(min(lead, 16 * dt) / dt)); ts += [(t0 - (j - 1 - i) * dt, dt) for i in range(j)]; pre = len(ts); ts += [(t0 + (i + 1) * dt, dt) for i in range(n)]
    rec = dict(kw=kw, h=s.h, dt=dt, org=s.org.tolist(), t=[], F=[], U=[], ev=[], lim=[], nb=0, joint=[], res=[], done=0); cur = s.geo(path(shape, 0.)[0])
    for q, (t, d) in enumerate(ts):
        c1 = path(shape, t)[0]; new = s.geo(c1); ev, kind = [], []
        if q >= pre and stepped:
            nx = s.geo(path(shape, t + dt)[0])
            for (k, z, kd) in changes(*cur, *new): ev.append((k, z)); kind.append('birth-' + kd)
            for (k, z, kd) in changes(*nx, *new):
                if (k, z) not in ev: ev.append((k, z)); kind.append('death-' + kd)
        lim_ = []
        if q >= pre:                                                                                    # kicks in the limit of a tiny piece, from the state at the step's start: every birth near a body corner, 1 in `every` of the others
            for (k, z, kd) in changes(*cur, *new):
                x = new[1][k, z, 1:3]; b, w = s.corner(c1, x); wt = 1 if b < 2.5 else every
                if wt > 1 and rg.random() * wt >= 1: continue
                dd, r = s.limit(k, t - d, t, dl * s.h, check=len(rec['lim']) + len(lim_) < chk, plant=pl); lim_.append(dict(kind='birth', t=t, dtl=dd, w=wt, x=x.tolist(), db=b, dr=w, **(r or dict(missing=1, I=[0., 0.]))))
            for (k, z, kd) in changes(*new, *cur):
                if dev and rg.random() * dev < 1:
                    x = cur[1][k, z, 1:3]; b, w = s.corner(c1, x); dd, r = s.limit(k, t - d, t, dl * s.h); lim_.append(dict(kind='death', t=t, dtl=dd, w=dev, x=x.tolist(), db=b, dr=w, **(r or dict(missing=1, I=[0., 0.]))))
            rec['lim'] += lim_
        F, o, v, c, U = s.step(t, d, ev if stepped else [], check=chk and len(rec['ev']) < chk, plant=pl); s.keep(v, c, U); cur0, cur = cur, new
        if q >= pre:
            rec['t'].append(t); rec['F'].append(F.tolist()); rec['U'].append(U.tolist()); rec['res'].append(s.res)
            for e, kd, r in zip(ev, kind, o):
                if r is None: r = dict(missing=1, I=[0., 0.])
                x = new[1][e[0], e[1], 1:3]; b, w = s.corner(c, x); rec['ev'].append(dict(t=t, kind=kd, cell=[e[0] // s.M, e[0] % s.M, e[1]], x=x.tolist(), db=b, dr=w, **r))
            if s.joint: rec['joint'].append([t, s.joint])
            rec['nb'] += len(changes(*cur0, *new)); rec['done'] += 1
        if time.time() - T0 > lim: break
    rec.update(unknowns=s.n, sec=time.time() - T0); json.dump(rec, open(out, 'w'))
    B = [e for e in rec['lim'] if e['kind'] == 'birth']; I = np.array([np.hypot(*e['I']) * e['w'] for e in B] or [0.]); print(os.path.basename(out), 'h', s.h, 'steps', rec['done'], 'unknowns', s.n, 'births', rec['nb'], 'measured', len(B), 'sum %.3e largest %.3e' % (I.sum(), I.max()), 'missing', sum('missing' in e for e in rec['lim']), 'force', np.round(rec['F'][-1], 4), 'maxres %.1e' % max(rec['res']), 'sec %.0f' % rec['sec'], flush=True); return rec


if __name__ == '__main__': main(sys.argv[1], **dict(a.split('=') for a in sys.argv[2:]))
