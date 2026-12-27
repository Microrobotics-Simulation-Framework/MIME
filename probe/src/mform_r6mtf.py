"""Form f of R6MTF, smallest plane build: "every face owns a stream function; a point blends the faces it can see".
Carries only: the plain room, closed, at rest; bodies = bars lying along the room's sides (any thickness, soft, squeezable, porous, rigid;
free, near a wall, on a wall, or sharing a side). Everything else raises NotImplementedError. Works in the room's own frame; the lattice
(cell h, origin off) stays in the world frame, so it is turned against the room. numpy + scipy only."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
from types import SimpleNamespace
import os
FINE = float(os.environ.get('MTF_FINE', 1)); SMAX, GROW, NS, CUT = .12/FINE, 1.3, 16, 1e-11
def bsp(s): s = np.abs(s); return np.where(s < 1, 2/3-s*s+s**3/2, np.where(s < 2, (2-s)**3/6, 0.))
def nodes(a, b, sa, sb):
    L = b-a; l = [0.]; r = [0.]; s, t = sa, sb
    while l[-1]+r[-1]+s+t < L:
        if l[-1] <= r[-1]: l.append(l[-1]+s); s = min(s*GROW, SMAX)
        else: r.append(r[-1]+t); t = min(t*GROW, SMAX)
    m = (a+l[-1]+b-r[-1])/2; o = [a+x for x in l[:-1]]+([m] if len(l)+len(r) > 2 else [])+[b-x for x in r[:-1]][::-1]; o = np.array(sorted(set(o)|{a, b}))
    return np.linspace(a, b, 5) if len(o) < 5 else o
def axis(br):
    gap = np.diff(br); s = [min(.02, min(gap[max(i-1, 0):i+1])/10)/FINE for i in range(len(br))]; return [nodes(br[i], br[i+1], s[i], s[i+1]) for i in range(len(gap))]
def drect(P, R):                                                   # distance from points to a rectangle (0 inside)
    dx = np.maximum(np.maximum(R[0]-P[..., 0], P[..., 0]-R[1]), 0); dy = np.maximum(np.maximum(R[2]-P[..., 1], P[..., 1]-R[3]), 0); return np.hypot(dx, dy)
def solve(sc, h=1., off=(.37, .21), old=None):
    import mscene as ms
    th, sh = sc['frame']; k, s = np.cos(th), np.sin(th); M = np.array([[k, s], [-s, k]]); sh = np.array(sh); back = lambda X: (np.asarray(X, float)-sh)@M.T
    room = back(sc['room']); W, H = ms.W, ms.H; fl = sc['fluid']
    if len(room) != 4 or np.abs(room-np.array(ms.PLAIN)).max() > 1e-9 or sc['open'] or sc['a'] != 0 or fl['n'] != 1 or sc.get('drive'): raise NotImplementedError('only the plain closed room at rest, plain fluid, is built')
    B = []
    for b in sc['bodies']:
        P = back(b['poly']); m = b['mat']
        if len(P) != 4 or not (np.allclose(np.sort(P[:, 0])[[0, 2]], np.sort(P[:, 0])[[1, 3]], atol=1e-9) and np.allclose(np.sort(P[:, 1])[[0, 2]], np.sort(P[:, 1])[[1, 3]], atol=1e-9)): raise NotImplementedError('only bars along the room sides are built')
        if m['rate'] or m['n'] != 1: raise NotImplementedError('told volume rate and shear-dependent bodies are not built')
        B.append(dict(R=(P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()), m=m, c=np.array([P[:, 0].mean(), P[:, 1].mean()])))
    if any(g is not None for g in sc['given']): raise NotImplementedError('told speeds are not built')
    rnd = lambda v: sorted(set(np.round(v, 9)))
    bx = rnd([0, W]+[v for b in B for v in b['R'][:2]]); by = rnd([0, H]+[v for b in B for v in b['R'][2:]]); ax, ay = axis(bx), axis(by)
    # pieces: (point a, point b, outward normal n of its owner), owners; a wall piece has owner -1
    pcs = {}
    def piece(a, b, n, own):
        key = tuple(np.round(sorted([tuple(a), tuple(b)]), 9).ravel()); pcs.setdefault(key, dict(a=np.array(a, float), b=np.array(b, float), own={}))['own'][own] = np.array(n, float)
    for i, b in enumerate(B):
        x0, x1, y0, y1 = b['R']; piece((x0, y0), (x1, y0), (0, -1), i); piece((x1, y0), (x1, y1), (1, 0), i); piece((x0, y1), (x1, y1), (0, 1), i); piece((x0, y0), (x0, y1), (-1, 0), i)
    walls = [dict(a=np.array(a, float), b=np.array(b, float), n=np.array(n, float)) for a, b, n in (((0, 0), (W, 0), (0, 1)), ((W, 0), (W, H), (-1, 0)), ((0, H), (W, H), (0, -1)), ((0, 0), (0, H), (1, 0)))]
    def onwall(p): return any(abs((p['a']-w['a'])@w['n']) < 1e-9 and abs((p['b']-w['a'])@w['n']) < 1e-9 for w in walls)
    pl = list(pcs.values())
    for p in pl:
        p['wall'] = onwall(p); e = p['b']-p['a']; i = next(iter(p['own'])); R = B[i]['R']; p['nb'] = (R[3]-R[2]) if abs(e[0]) > abs(e[1]) else (R[1]-R[0])
        if p['wall'] or len(p['own']) > 1: raise NotImplementedError('a body touching a wall or another body: the corner rule for it is not built')
    D = 2*h; blocks = []; nb = 0
    def geo(p, X):                                                 # distance to the segment, signed distance to its line (along n0), nearest point
        e = p['b']-p['a']; t = np.clip((X-p['a'])@e/(e@e), 0, 1); F = p['a']+t[:, None]*e; L = np.sqrt(e@e); ell = min(L/2, p['nb']); g = lambda z: (lambda c: 3*c*c-2*c**3)(np.clip(z/ell, 0, 1)); return np.hypot(*(X-F).T), F, g(t*L)*g((1-t)*L)
    def see(X, F, d, obst):                                        # smooth seeing: 1 clear, 0 hidden
        if not obst: return np.ones(len(X))
        acc = np.zeros(len(X))
        for R in obst:
            for tau in (np.arange(NS)+1.)/NS: acc += (tau*d/(drect(X+tau*(F-X), R)+1e-9*d+1e-300))**6
        v = (acc/NS+1)**(-1/6.); return 3*v*v-2*v**3
    for xa in ax:
        for ya in ay:
            xc, yc = (xa[1:]+xa[:-1])/2, (ya[1:]+ya[:-1])/2; X = np.stack(np.meshgrid(xc, yc, indexing='ij'), 2).reshape(-1, 2); wq = np.outer(np.diff(xa), np.diff(ya)).ravel(); mid = X.mean(0)
            inb = [i for i, b in enumerate(B) if b['R'][0] < mid[0] < b['R'][1] and b['R'][2] < mid[1] < b['R'][3]]; body = inb[0] if inb else -1
            a = {}; dl = {}; we = {}
            if body < 0:
                for j, w in enumerate(walls):
                    d = np.abs((X-w['a'])@w['n']); F = X-np.outer((X-w['a'])@w['n'], w['n']); a[('w', j)] = see(X, F, d, [b['R'] for b in B])*np.where(d < D, (1-np.minimum(d, D)/D)**2, 0)/d
                for j, p in enumerate(pl):
                    for o, n in p['own'].items():
                        if len(p['own']) > 1: continue             # a shared side has no fluid side
                        d, F, wl = geo(p, X); sg = (X-p['a'])@n; q = np.clip(sg/d, 0, 1)
                        if q.max() <= 0 or d.min() >= D: continue
                        we[j] = wl; a[('p', j)] = q*q*see(X, F, d, [b['R'] for i, b in enumerate(B) if i != o])*np.where(d < D, (1-np.minimum(d, D)/D)**2, 0)/d
            else:
                for j, p in enumerate(pl):
                    if body in p['own']: d, F, we[j] = geo(p, X); a[('p', j)] = np.where(d < D, (1-np.minimum(d, D)/D)**2, 0)/d; dl[j] = d
            S = 1/D+sum(a.values()); r = {k_: v/S for k_, v in a.items()}; T = (3-2/D/S)/D**2/S**2+sum(v*v*(3-2*v) for v in r.values()); Hh = {k_: v*v*(3-2*v)/T for k_, v in r.items()}
            blocks.append(dict(xc=xc, yc=yc, X=X, w=wq, body=body, H=Hh, dl=dl, we=we, th=1-sum(v*v for v in r.values()), sl=slice(nb, nb+len(X)), shp=(len(xc), len(yc)))); nb += len(X)
    # lattice splines over the room (world frame)
    Xw = [b['X']@M+sh for b in blocks]; allX = np.concatenate(Xw); lo = np.floor((allX.min(0)-off)/h).astype(int)-2; hi = np.ceil((allX.max(0)-off)/h).astype(int)+2
    def N(j, Xb): return bsp((Xb[:, 0]-off[0])/h-j[0])*bsp((Xb[:, 1]-off[1])/h-j[1])
    cols = []; names = []                                          # each column: U, V, Ux, Vy, Sh over all points
    def push(fs, kind, name):                                      # fs: list over blocks of None or array; kind 's' stream, 'u', 'v' plain speed
        o = np.zeros((5, nb)); 
        for b, f in zip(blocks, fs):
            if f is None: continue
            f = f.reshape(b['shp']); gx = lambda z: np.gradient(z, b['xc'], axis=0, edge_order=2); gy = lambda z: np.gradient(z, b['yc'], axis=1, edge_order=2)
            if kind == 's': U, V = gy(f), -gx(f)
            else: U, V = (f, 0*f) if kind == 'u' else (0*f, f)
            o[:, b['sl']] = [z.ravel() for z in (U, V, gx(U), gy(V), gy(U)+gx(V))]
        if np.abs(o[:2]).max() > 1e-13: cols.append(o); names.append(name)
    rigid = [i for i, b in enumerate(B) if b['m']['mu'] is None]
    def Hsum(b, i): return sum(v for (t, j), v in b['H'].items() if t == 'p' and i in pl[j]['own'] and not pl[j]['wall'])
    for i in rigid:                                                # rigid motion + constant; a rigid bar on a wall is not built
        if any(p['wall'] for p in pl if i in p['own']): raise NotImplementedError('a rigid bar on a wall is not built')
        c = B[i]['c']
        for nm, fn in (('ux', lambda X: X[:, 1]-c[1]), ('uy', lambda X: -(X[:, 0]-c[0])), ('w', lambda X: -((X-c)**2).sum(1)/2), ('c', lambda X: 1+0*X[:, 0])): push([fn(b['X']) if b['body'] == i else (Hsum(b, i)*fn(b['X']) if b['body'] not in rigid else None) for b in blocks], 's', ('rig', i, nm))
    for jx in range(lo[0], hi[0]+1):
        for jy in range(lo[1], hi[1]+1):
            Nb = [N((jx, jy), x) for x in Xw]
            if max(n.max() for n in Nb) < 1e-14: continue
            push([None if b['body'] in rigid else (1-sum(b['H'].values()))*n for b, n in zip(blocks, Nb)], 's', ('Psi', jx, jy))
            for j, p in enumerate(pl):
                if p['wall'] or any(o in rigid for o in p['own']): continue
                push([b['H'][('p', j)]*b['we'][j]*n if ('p', j) in b['H'] and b['body'] not in rigid else None for b, n in zip(blocks, Nb)], 's', ('face', j, jx, jy))
                for o in p['own']: push([b['H'][('p', j)]*b['dl'][j]**2*n if b['body'] == o and ('p', j) in b['H'] else None for b, n in zip(blocks, Nb)], 's', ('bend', j, o, jx, jy))
            for i, bd in enumerate(B):
                if i not in rigid: push([Hsum(b, i)*n if b['body'] not in rigid else None for b, n in zip(blocks, Nb)], 's', ('body', i, jx, jy))
                if bd['m']['lam'] is not None and bd['m']['mu'] is not None:
                    for kd in 'uv': push([b['th']*n if b['body'] == i else None for b, n in zip(blocks, Nb)], kd, ('in', i, kd, jx, jy))
    C = np.array(cols); U, V, Ux, Vy, Sh = (C[:, i] for i in range(5)); w = np.concatenate([b['w'] for b in blocks]); X = np.concatenate([b['X'] for b in blocks]); bod = np.concatenate([np.full(len(b['X']), b['body']) for b in blocks])
    prop = lambda key, d: np.array([d if i < 0 else (B[i]['m'][key] or 0.) for i in bod]); mu = prop('mu', fl['mu']); kk = prop('k', fl['k']); lam = prop('lam', 0.)
    A = 2*((Ux*(mu*w))@Ux.T+(Vy*(mu*w))@Vy.T+.5*(Sh*(mu*w))@Sh.T)+(U*(kk*w))@U.T+(V*(kk*w))@V.T+((Ux+Vy)*(lam*w))@(Ux+Vy).T
    rhs = []
    for l in sc['loads']:
        if 'body' not in l: raise NotImplementedError('pressure loads are not built')
        f = (np.array(l['f0'])+((X@M+sh)-np.array(l['c']))@np.array(l['A']).T)@M.T; m_ = (bod == l['body'])*w; rhs.append(U@(f[:, 0]*m_)+V@(f[:, 1]*m_))
    rhs = np.array(rhs).T.reshape(len(A), -1); sdiag = np.sqrt(np.diag(A)); e, Q = np.linalg.eigh(A/np.outer(sdiag, sdiag)); ok = e > CUT*e.max(); c = (Q[:, ok]@((Q[:, ok].T@(rhs/sdiag[:, None]))/e[ok][:, None]))/sdiag[:, None]
    P = rhs.T@c; m = rhs.shape[1]; fu = np.concatenate([U.T@c, np.zeros((nb, 1))], 1); fv = np.concatenate([V.T@c, np.zeros((nb, 1))], 1)
    its = [(b, RGI((b['xc'], b['yc']), np.stack([fu[b['sl']], fv[b['sl']]], -1).reshape(b['shp']+(m+1, 2)), bounds_error=False, fill_value=None)) for b in blocks]
    def flow(Xq):
        p = back(Xq); o = np.zeros((m+1, len(p), 2)); ix = np.clip(np.searchsorted(bx, p[:, 0])-1, 0, len(ax)-1); iy = np.clip(np.searchsorted(by, p[:, 1])-1, 0, len(ay)-1); ib = ix*len(ay)+iy
        for n_, (b, f) in enumerate(its):
            s_ = ib == n_
            if s_.any(): o[:, s_] = np.moveaxis(f(p[s_]), 0, 1)@M
        return o
    return SimpleNamespace(P=P, flow=flow, W=0., F=np.zeros((len(B), 3)), warn=False, mark=0., info=dict(unknowns=len(A), kept=int(ok.sum()), stored=len(A)*(len(A)+1)//2, steps=0, cells=int(round(W*H/h/h)), points=nb))
if __name__ == '__main__':
    import sys, time, resource, mscene as ms
    S = ms.openset()
    for nm in sys.argv[2:]:
        t0 = time.time()
        try: r = solve(S[nm], h=float(sys.argv[1])); print(nm, 'P diag', np.array2string(np.diag(r.P), precision=5), r.info, '%.0f s' % (time.time()-t0), '%.2f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6), flush=True)
        except NotImplementedError as e: print(nm, 'cannot carry:', e)
