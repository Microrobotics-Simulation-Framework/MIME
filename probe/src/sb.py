"""Seam between a carried patch and a fixed periodic lattice, everything a sum of products of line functions.
psi or v = W * patch + (1-W) * fixed, W = w(x)w(y). Least a/2 |v-w0|^2 + D(v):D(v). Exact or weighted-point integration."""
import sys, json, numpy as np, scipy.linalg as sl
L = 10.0; C0 = np.array([5.13, 4.91]); DIR = np.array([1.0, 0.6])
def step(s):  # fifth-degree step, value and two slopes; accurate near 0
    s = np.clip(s, 0, 1); return s**3*(10-15*s+6*s*s), 30*s*s*(1-s)**2, 60*s*(1-s)*(1-2*s)
def win(x, r0, R):  # w and u = 1-w each accurate where small
    d = np.abs(x); sg = np.sign(x); k = 1/(R-r0)
    u, u1, u2 = step((d-r0)*k); w, _, _ = step((R-d)*k)
    return [w, -u1*k*sg, -u2*k*k], [u, u1*k*sg, u2*k*k]
def card(t, p):  # cardinal spline of degree p on [0,p+1], value and two slopes
    def b(t, p):
        if p == 0: return ((t >= 0) & (t < 1)).astype(float)
        return (t*b(t, p-1) + (p+1-t)*b(t-1, p-1))/p
    return [b(t, p), b(t, p-1)-b(t-1, p-1), b(t, p-2)-2*b(t-1, p-2)+b(t-2, p-2)]
def hat(t): a = np.abs(t); m = a < 1; return [(1-a)*m, -np.sign(t)*m, 0*t]
def vert(t): a = np.abs(t); m = a < 1; return [(1-a)**2*m, -2*(1-a)*np.sign(t)*m, 2.0*m]  # same span as the nodal pair, no near-equal newborns
def mid(t): m = (t > 0) & (t < 1); return [4*t*(1-t)*m, (4-8*t)*m, -8.0*m]
def fam(kind, x, h, ids, per):  # line functions at x: three arrays (points, functions); per = period in cells or None
    out = []
    for i in ids:
        t = x/h - (i if kind != 'q2' else i//2)
        if per:
            if kind[0] == 's': t = t % per
            else: t = (t + per/2) % per - per/2
        if kind[0] == 's': f = card(t, int(kind[1]))
        elif kind == 'hat': f = hat(t)
        elif kind in ('bub', 'bus'):
            f = mid(t)
            if kind == 'bus': f = [f[0]**2, 2*f[0]*f[1], 2*f[1]**2+2*f[0]*f[2]]
        else: f = vert(t) if i % 2 == 0 else mid(t if not per else t)
        s = 1/h; out.append([f[0], f[1]*s, f[2]*s*s])
    o = np.array(out); return [o[:, m].T for m in range(3)]
def times(a, F):  # slopes of a product of a window factor and a family
    a = [q[:, None] for q in a]
    return [a[0]*F[0], a[1]*F[0]+a[0]*F[1], a[2]*F[0]+2*a[1]*F[1]+a[0]*F[2]]
def gauss(br, n):
    g, w = np.polynomial.legendre.leggauss(n); br = np.asarray(br); a = br[:-1, None]; d = np.diff(br)[:, None]
    k = d[:, 0] > 1e-14; return (a+d*(g+1)/2)[k].ravel(), (d*w/2)[k].ravel()
class Line:  # all families at a set of points of one direction
    def __init__(s, x, c, P):
        s.x = x; y = x-c; y = (y+L/2) % L-L/2; s.y = y; s.w, s.u = win(y, P['r0'], P['R']); s.P = P; s.mem = {}
    def f(s, name):
        if name not in s.mem:
            P = s.P; tag, kind, h, sc = name
            if tag[0] == 'P':
                n = round(P['R']/h); ids = {'s': range(-n-int(kind[1]) if kind[0] == 's' else 0, n), 'h': range(-n, n+1), 'q': range(-2*n, 2*n+1)}[kind[0]]
                F = fam(kind, s.y, h, ids, None); r = times(s.w, F)
            elif tag[0] == 'F':
                N = round(L/h); F = fam(kind, s.x, h, range(N if kind != 'q2' else 2*N), N)
                r = F if tag == 'F' else times(s.u if tag == 'Fu' else s.w, F)
            else:  # target psi: two smooth products
                k = 2*np.pi/L; a, b, ph, e = kind
                r = [(np.sin(a*k*s.x+ph)+e*np.cos(b*k*s.x))[:, None], (a*k*np.cos(a*k*s.x+ph)-e*b*k*np.sin(b*k*s.x))[:, None], (-(a*k)**2*np.sin(a*k*s.x+ph)-e*(b*k)**2*np.cos(b*k*s.x))[:, None]]
            s.mem[name] = r
        return s.mem[name]
def rules(q, P, mode, n):
    c = C0+q; R = []; brs = []
    for d in range(2):
        fx = np.arange(0, L+1e-9, P['hf']/2 if P.get('half') else P['hf']); pt = c[d]+np.arange(-P['R'], P['R']+1e-9, P['h']/2 if P.get('half') else P['h'])
        ring = c[d]+np.array([-P['R'], -P['r0'], P['r0'], P['R']]); brs.append((fx, pt, np.unique(np.r_[fx, np.r_[pt, ring] % L])))
    if mode == 'exact':
        l = [Line(*[gauss(brs[d][2], n)[0], c[d], P]) for d in range(2)]; w = [gauss(brs[d][2], n)[1] for d in range(2)]
        return [(l[0], w[0], l[1], w[1])]
    pl, fl = [], []
    for d in range(2):
        x, w = gauss(brs[d][1], n); pl.append((Line(x, c[d], P), w)); x, w = gauss(brs[d][0], n); fl.append((Line(x, c[d], P), w))
    (p0, a0), (p1, a1) = pl; (f0, b0), (f1, b1) = fl
    return [(p0, a0*p0.w[0], p1, a1*p1.w[0]), (f0, b0*f0.u[0], f1, b1), (f0, b0*f0.w[0], f1, b1*f1.u[0])]
def grp(tag, kind, h):  # group = list of (x family, y family)
    if tag == 'P': return [(('P', kind, h, 0),)*2]
    return [(('Fu', kind, h, 0), ('F', kind, h, 0)), (('Fw', kind, h, 0), ('Fu', kind, h, 0))]
TG = [(('T', (1, 2, .3, .5), 0, 0), ('T', (1, 1, 1.1, .4), 0, 0)), (('T', (2, 1, .7, .3), 0, 0), ('T', (1, 2, 2.0, .6), 0, 0))]
def gram(RU, A, oa, B, ob):  # oa, ob: lists of (coef, m, n)
    tot = 0
    for X, wx, Y, wy in RU:
        for (ax, ay) in A:
            for (bx, by) in B:
                for ca, m, n in oa:
                    for cb, mm, nn in ob:
                        tot = tot + ca*cb*np.kron((X.f(ax)[m]*wx[:, None]).T @ X.f(bx)[mm], (Y.f(ay)[n]*wy[:, None]).T @ Y.f(by)[nn])
    return tot
PSI = [([(1, 0, 1)], 'a'), ([(-1, 1, 0)], 'a'), ([(2, 1, 1)], 1), ([(1, 0, 2), (-1, 2, 0)], 1)]  # A = a M + 2 D:D ; 2*(2 pxy^2)=(2pxy)^2 ; 2*(..)^2/2
PTS = np.random.default_rng(5).uniform(0, L, (600, 2))
def at(A, q, P, ops):  # values at the fixed points
    l = [Line(PTS[:, d], (C0+q)[d], P) for d in range(2)]; r = 0
    for c, m, n in ops:
        for ax, ay in A: X = l[0].f(ax)[m]; Y = l[1].f(ay)[n]; r = r + c*(X[:, :, None]*Y[:, None, :]).reshape(len(PTS), -1)
    return r
def solve_psi(q, P, a, mode, n, body=False, drop=0.):
    RU = rules(q, P, mode, n); G = [grp('P', P['kind'], P['h']), grp('F', P['kind'], P['hf'])]; ng = 2
    A = [[0, 0], [0, 0]]
    for i in range(2):
        for j in range(i, 2):
            A[i][j] = sum((a if s == 'a' else 1)*gram(RU, G[i], o, G[j], o) for o, s in PSI); A[j][i] = A[i][j].T
    A = np.block(A); b = np.concatenate([a*sum(gram(RU, g, o, TG, o) for o, s in PSI[:2]).sum(1) if False else sum(a*sum(gram(RU, g, o, [t], o)[:, 0] for t in TG) for o, s in PSI[:2]) for g in G])
    ww = sum(a*sum(gram(RU, [t], o, [s2], o)[0, 0] for t in TG for s2 in TG) for o, _ in PSI[:2])
    g0 = np.concatenate([sum(np.kron((X.f(ax)[0]*wx[:, None]).sum(0), (Y.f(ay)[0]*wy[:, None]).sum(0)) for X, wx, Y, wy in RU for ax, ay in g) for g in G])
    nP = len(b)-round(L/P['hf'])**2; T = np.eye(len(b)); lift = None
    if body:
        p = int(P['kind'][1]); m = round(P['R']/P['h']); ids = np.arange(-m-p, m); nb = round(1/P['h'])
        on = (ids > -nb-p-1) & (ids < nb); O = np.kron(on, on); full = np.zeros(len(b)); full[:nP] = O
        keep = np.r_[~O, np.ones(len(b)-nP, bool)]; T = np.c_[np.eye(len(b))[:, keep], full]
        gy = np.kron(np.ones(len(ids)), (ids+(p+1)/2)*P['h']); lift = np.zeros(len(b)); lift[:nP] = O*gy  # psi = y on the body: speed (1,0)
    s = A.diagonal().copy()
    if drop: # control: fixed functions kept only over half strength
        s0 = gram(RU, [(('F', P['kind'], P['hf'], 0),)*2], PSI[2][0], [(('F', P['kind'], P['hf'], 0),)*2], PSI[2][0]).diagonal(); s1 = gram(RU, G[1], PSI[2][0], G[1], PSI[2][0]).diagonal()
        k = np.r_[np.ones(nP, bool), s1 > drop*s0]; T = T[:, k]
    A2 = T.T @ A @ T; g2 = T.T @ g0; bs = {}; E = []; V = []
    d = A2.diagonal(); k = d > 0; A2 = A2[k][:, k]; T = T[:, k]; sc = 1/np.sqrt(A2.diagonal()); M = A2*sc*sc[:, None]; g2 = g2[k]*sc; g2 /= np.linalg.norm(g2); M = M+np.outer(g2, g2)
    lam, Q = np.linalg.eigh(M); ok = lam > 1e-14; info = [int(k.sum()), int(ok.sum()), float(lam[0])]
    f = lambda r: T @ (sc*(Q[:, ok] @ ((Q[:, ok].T @ (sc*(T.T @ r)))/lam[ok])))
    AV = np.concatenate([at(g, q, P, [(1, 0, 1)]) for g in G], 1), np.concatenate([at(g, q, P, [(-1, 1, 0)]) for g in G], 1)
    x = f(b); xs = [(x, ww/2-b @ x/2)]
    if lift is not None: r = -A @ lift; y = f(r); xs.append((y+lift, (lift @ A @ lift-r @ y)/2))
    for x, e in xs: E.append(e); v = np.r_[AV[0] @ x, AV[1] @ x]; V.append(v)
    return E, V, info
def solve_v(q, P, a, mode, n, ph=1.0, rcut=1e-11, vk='q2', bub=None):
    P = dict(P, half=ph < 1); RU = rules(q, P, mode, n); G = [grp('P', vk, P['h']), grp('F', vk, P['hf'])]+([grp('F', bub, P['hf'])] if bub else []); H = [grp('P', 'hat', ph*P['h']), grp('F', 'hat', ph*P['hf'])]
    I, X, Y = [(1, 0, 0)], [(1, 1, 0)], [(1, 0, 1)]
    g = lambda A, oa, B, ob: np.block([[gram(RU, i, oa, j, ob) for j in B] for i in A])
    M = g(G, I, G, I); xx = g(G, X, G, X); yy = g(G, Y, G, Y); xy = g(G, X, G, Y)
    A = np.block([[a*M+2*xx+yy, xy.T], [xy, a*M+2*yy+xx]]); B = np.c_[g(H, I, G, X), g(H, I, G, Y)]  # comp 1 tested by d/dy, comp 2 by d/dx
    b = np.concatenate([a*sum(np.concatenate([gram(RU, i, I, [t], o)[:, 0] for i in G]) for t in TG) for o in ([(1, 0, 1)], [(-1, 1, 0)])])
    ww = a*sum(gram(RU, [t], o, [s], o)[0, 0] for t in TG for s in TG for o in ([(1, 0, 1)], [(-1, 1, 0)]))
    k = A.diagonal() > 0; A = A[k][:, k]; sc = 1/np.sqrt(A.diagonal()); A = A*sc*sc[:, None]; b = b[k]*sc; B = B[:, k]*sc
    lam, Q = np.linalg.eigh(A); ok = lam > 1e-14; Z = Q[:, ok]/np.sqrt(lam[ok]); BZ = B @ Z
    rn = np.linalg.norm(BZ, axis=1); kr = rn > 0; BZ = BZ[kr]/rn[kr][:, None]; bz = Z.T @ b
    U, S, Vt = np.linalg.svd(BZ, full_matrices=False); rk = S > rcut*S[0]; x = bz-Vt[rk].T @ (Vt[rk] @ bz)
    AV = np.concatenate([at(i, q, P, I) for i in G], 1); full = np.zeros(len(k)); full[k] = sc*(Z @ x); m = len(k)//2
    return [ww/2-bz @ x/2], [np.r_[AV @ full[:m], AV @ full[m:]]], [int(k.sum()), int(ok.sum()), float(lam[0]), int(kr.sum()), int(rk.sum()), float(S[rk][-1]), float(S[~rk].max() if (~rk).any() else 0)]
ARMS = dict(
 S=lambda q, P, a: solve_psi(q, dict(P, kind='s2'), a, 'exact', 10), S3=lambda q, P, a: solve_psi(q, dict(P, kind='s3'), a, 'exact', 10),
 SB=lambda q, P, a: solve_psi(q, dict(P, kind='s2'), a, 'exact', 10, body=True), SD=lambda q, P, a: solve_psi(q, dict(P, kind='s2'), a, 'exact', 10, drop=.5),
 SW=lambda q, P, a: solve_psi(q, dict(P, kind='s2'), a, 'w', 4), SW8=lambda q, P, a: solve_psi(q, dict(P, kind='s2'), a, 'w', 8), SW3=lambda q, P, a: solve_psi(q, dict(P, kind='s3'), a, 'w', 4),
 H=lambda q, P, a: solve_v(q, P, a, 'exact', 10), HF=lambda q, P, a: solve_v(q, P, a, 'exact', 10, ph=.5), HW=lambda q, P, a: solve_v(q, P, a, 'w', 4), HW8=lambda q, P, a: solve_v(q, P, a, 'w', 8))
ARMS.update({k+w: (lambda q, P, a, m=m, n=n, b=b: solve_v(q, P, a, m, n, vk='s2', bub=b)) for k, b in (('HS', None), ('HSb', 'bub'), ('HSq', 'bus')) for w, m, n in (('', 'exact', 10), ('w', 'w', 6))})
def dif(A, B, E0, V0):
    return [abs(x-y)/e for x, y, e in zip(A[0], B[0], E0)], [np.linalg.norm(x-y)/np.linalg.norm(v) for x, y, v in zip(A[1], B[1], V0)]
def main(arm, h, a):
    P = dict(r0=2.7, R=4.0, h=h, hf=h); F = lambda t: ARMS[arm](t*h*DIR, P, a)
    res = dict(arm=arm, h=h, a=a); mem = {}
    def f(t):
        if t not in mem: mem[t] = F(t)
        return mem[t]
    ts = np.arange(65)/64; Y = [f(t) for t in ts]; E0 = [abs(np.mean([y[0][i] for y in Y])) for i in range(len(Y[0][0]))]; V0 = Y[0][1]
    dd = lambda s, t: dif(f(s), f(t), E0, V0); nE = len(E0)
    D = np.array([np.r_[tuple(dd(s, t))] for s, t in zip(ts[:-1], ts[1:])]); med = np.median(D, 0)*64
    res['spread_E'] = [float(np.ptp([y[0][i] for y in Y])/E0[i]) for i in range(nE)]; res['median_slope'] = med.tolist(); res['info'] = [Y[0][2], Y[31][2]]
    noise = np.max([np.r_[tuple(dif(F(t), F(t+1e-10), E0, V0))] for t in (.1234, .4567, .789)], 0); res['noise'] = noise.tolist()
    # geometry: births = flat top edge passes a fixed line; crossings = patch line passes a fixed line is the same set shifted
    lad = [10.0**-k for k in (2, 3, 4, 5, 6)]; ev = {}
    for d in range(2):
        for nm, off in [('edge+', 2.7), ('edge-', -2.7), ('cross', 0.0)]:
            c = C0[d]+off; g = h; x = (np.ceil(c/g)*g-c)/(DIR[d]*h)
            ev[f'{nm}{"xy"[d]}'] = x
            if arm in ('HF', 'HW', 'HW8') and nm != 'cross': g = h/2; ev[f'{nm}{"xy"[d]}half'] = (np.ceil(c/g)*g-c)/(DIR[d]*h)
    res['events'] = {k: dict(t=x, d=[np.r_[tuple(dd(x-m/2, x+m/2))].tolist() for m in lad], info=[f(x-5e-7)[2], f(x+5e-7)[2]]) for k, x in ev.items()}
    def cut(s, t, i):  # keep the quarter that stands out most, for one answer i
        out = []
        while t-s > 1e-6:
            z = np.linspace(s, t, 5); v = [np.r_[tuple(dd(p, r))][i] for p, r in zip(z[:-1], z[1:])]; j = int(np.argmax(v)); s, t = z[j], z[j+1]; out.append((t-s, v[j]))
        return s, out, [f(s)[2], f(t)[2]]
    res['search'] = []; ch = ['E', 'V']
    for i in range(len(med)):
        A = D[:, i]; st = np.abs(A-(np.roll(A, 1)+np.roll(A, -1))/2); S = float(A.max()*64/med[i]); Jm = 0; tr = []
        for j in np.argsort(-st)[:3]:
            s, o, inf = cut(ts[j], ts[j+1], i); o = [x for x in o if x[1] > 10*noise[i]]
            S = max([S]+[x[1]/x[0]/med[i] for x in o]); tr.append(dict(t=s, d=o[::3]+o[-1:], info=inf))
        res['search'].append(dict(what=('E' if i < nE else 'V')+str(i % nE), S=S, trail=tr))
    # step between neighbours a millionth apart at 200 random places
    r = np.random.default_rng(1).uniform(0, 1, 100); r = np.array([np.r_[tuple(dif(F(t), F(t+1e-6), E0, V0))] for t in r]); res['rand1e-6'] = [np.median(r, 0).tolist(), r.max(0).tolist()]
    print(json.dumps(res))
if __name__ == '__main__': main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
