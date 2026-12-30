"""scene8.py: read a plane scene of round 8 (numpy and scipy only; no mesh, no form in it). IFACE.md explains it.
S = Scene('scenes/slot-1.json');  S.room, S.bodies[i].outline / .rest / .stiff / .rho / .K / .fwd / .inv;  S.where(x);  S.mu(lab), S.rho(lab);  S.names, S.force(j, x, lab);  S.laws"""
import json, os, numpy as np
from scipy.spatial import cKDTree
def inpoly(x, P):
    q = np.roll(P, -1, 0); c = np.zeros(len(x), bool)
    for (a, b), (e, f) in zip(P, q):
        if b == f: continue
        k = (b > x[:, 1]) != (f > x[:, 1]); c[k] ^= x[k, 0] < (e-a)*(x[k, 1]-b)/(f-b)+a
    return c
def area(P):                                       # area, middle, polar moment about the middle
    P = np.asarray(P, float); o = P.mean(0); P = P-o; Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; c = ((P+Q)*k[:, None]).sum(0)/(6*A); p, q = P-c, Q-c; k = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]; J = (k*((p*p).sum(1)+(p*q).sum(1)+(q*q).sum(1))).sum()/12; return A, c+o, J
FN = {k: getattr(np, k) for k in ('sin', 'cos', 'exp', 'sqrt', 'tanh', 'pi')}
def ev(e, **v): n = len(v['x']); return np.broadcast_to(np.asarray(eval(e, {'__builtins__': {}}, {**FN, **v}), float), (n,))
class Pose:
    """rest place X -> place in the room x. rigid: c, th. bent: the centre line has the direction th(s) = th + k0 s - k1/w cos(w s + p) + turn/2 tanh(s/b); lines across stay straight; area is kept exactly"""
    def __init__(s, d):
        s.d = d; s.c = np.array(d['c'], float); s.th = d['th']; s.bent = d['type'] == 'bent'
        if s.bent:
            L = s.L = d['L']; n = 4000; z = np.linspace(-L, L, n+1); g, w = np.polynomial.legendre.leggauss(4); h = z[1]-z[0]; q = z[:-1, None]+h*(g+1)/2; a = s.ang(q)[0]; o = np.stack([np.cos(a)@w, np.sin(a)@w], 1)*h/2; C = np.r_[np.zeros((1, 2)), np.cumsum(o, 0)]; s.z, s.C, s.h = z, C-C[n//2], h
    def ang(s, z):                                 # direction, curvature, its slope
        d = s.d; k0, k1, w, p, T, b = [d.get(k, v) for k, v in (('k0', 0.), ('k1', 0.), ('w', 1.), ('p', 0.), ('turn', 0.), ('b', 1.))]; t = np.tanh(z/b); q = 1-t*t; return s.th+k0*z-k1/w*np.cos(w*z+p)+T/2*t, k0+k1*np.sin(w*z+p)+T/2/b*q, k1*w*np.cos(w*z+p)-T/b/b*t*q
    def line(s, z):
        i = np.clip(((z-s.z[0])/s.h).astype(int), 0, len(s.z)-2); u = (z-s.z[i])/s.h; a, b = s.C[i], s.C[i+1]; ta, tb = [np.stack([np.cos(q), np.sin(q)], 1)*s.h for q in (s.ang(s.z[i])[0], s.ang(s.z[i+1])[0])]; u = u[:, None]; return a*(1+2*u)*(1-u)**2+ta*u*(1-u)**2+b*u*u*(3-2*u)+tb*u*u*(u-1)
    def fwd(s, X):                                 # -> x (n, 2), F = dx/dX (n, 2, 2)
        X = np.atleast_2d(np.asarray(X, float))
        if not s.bent: c, q = np.cos(s.th), np.sin(s.th); R = np.array([[c, -q], [q, c]]); return X@R.T+s.c, np.tile(R, (len(X), 1, 1))
        S, Y = X.T; a, k, dk = s.ang(S); r = np.sqrt(np.maximum(1-2*k*Y, 1e-6)); y = 2*Y/(1+r); t = np.stack([np.cos(a), np.sin(a)], 1); n = np.stack([-t[:, 1], t[:, 0]], 1); ys = dk*y*y/2/r; return s.c+s.line(S)+n*y[:, None], np.stack([t*r[:, None]+n*ys[:, None], n/r[:, None]], 2)
    H = 0.                                         # thickness, set by the body
    def inv(s, x, n=30):                           # Newton from the nearest of a grid of places in the body; meant for places in or near the body
        x = np.atleast_2d(np.asarray(x, float))
        if not s.bent: c, q = np.cos(s.th), np.sin(s.th); return (x-s.c)@np.array([[c, -q], [q, c]])
        m = np.arange(-.5*s.L, .5*s.L+1e-9, min(.01, .25*s.H+1e-3)); G = np.stack(np.meshgrid(m, np.linspace(-.5, .5, 7)*s.H, indexing='ij'), 2).reshape(-1, 2); X = G[cKDTree(s.fwd(G)[0]).query(x)[1]].copy()
        for _ in range(n): f, F = s.fwd(X); d = np.linalg.solve(F, (x-f)[..., None])[..., 0]; X = X+d; X[:, 0] = np.clip(X[:, 0], -s.L, s.L)
        return X
class Body:
    def __init__(s, d): s.d = d; s.pose = Pose(d['pose']); s.outline = np.array(d['outline'], float); s.rest = np.array(d['rest'], float); s.pose.H = float(np.ptp(s.rest[:, 1])); s.rigid = d['stiff'] == 'rigid'; s.stiff = np.inf if s.rigid else float(d['stiff']); s.rho = float(d.get('rho', 0)); s.K = d.get('K'); s.fwd = s.pose.fwd; s.inv = s.pose.inv; s.area, s.mid, s.J = area(s.outline)
class Law:
    """energy per time += integral of (row . (u, v, u_x, u_y, v_x, v_y))^2 over the body (on = 'body') or along its outline (on = 'face': row may use the unit direction tx, ty along the face)"""
    def __init__(s, d): s.d = d; s.on = d['on']; s.body = d['body']
    def rows(s, x, t=None): v = dict(x=x[:, 0], y=x[:, 1]); v.update(dict(tx=t[:, 0], ty=t[:, 1]) if t is not None else {}); return np.sqrt(s.d['weight'])*np.stack([ev(e, **v) for e in s.d['row']], 1)
class Field:                                       # a given speed field: six-point triangles over the whole room
    def __init__(s, f): z = np.load(f); s.V, s.T, s.G, s.u = [z[k].astype(float if k in 'Vu' else int) for k in ('V', 'T', 'G', 'u')]; a = s.V[s.T[:, 0]]; s.a = a; s.Ji = np.linalg.inv(np.stack([s.V[s.T[:, 1]]-a, s.V[s.T[:, 2]]-a], 2)); s.k = cKDTree(s.V[s.T].mean(1))
    def __call__(s, x):
        x = np.atleast_2d(x); o = np.zeros((len(x), 2)); left = np.arange(len(x))
        for m in (12, 60, 400):
            if not len(left): break
            m = min(m, len(s.T)); c = s.k.query(x[left], m)[1]; r = np.einsum('pcij,pcj->pci', s.Ji[c], x[left, None]-s.a[c]); q = np.minimum(r.min(2), 1-r.sum(2)); j = q.argmax(1); i = np.arange(len(left)); ok = (q[i, j] > -1e-9) | (m >= min(400, len(s.T))); i, j = i[ok], j[ok]; r = r[i, j]; r = np.clip(r, 0, 1); l = np.stack([1-r.sum(1), r[:, 0], r[:, 1]], 1); B = np.concatenate([l*(2*l-1), 4*np.stack([l[:, 0]*l[:, 1], l[:, 1]*l[:, 2], l[:, 2]*l[:, 0]], 1)], 1); o[left[i]] = np.einsum('pi,pid->pd', B, s.u[s.G[c[i, j]]]); left = left[~ok]
        return o
class Sheet:                                       # R8HLD: a given flow with a thin layer far from every surface: curl of [way along, soft edge] x thick x ln cosh(way across / thick)
    def __init__(s, d): s.c, s.R, s.t, s.A = np.array(d['c'], float), d['R'], d['thick'], d['speed']
    def __call__(s, x):
        X, Y = ((np.atleast_2d(x)-s.c)/s.R).T; q = X*X+Y*Y; B = np.exp(-q*q); e = Y*s.R/s.t; a = np.abs(e); f = s.t*(a+np.log1p(np.exp(-2*a))-np.log(2)); return s.A*np.stack([B*np.tanh(e)-f*B*4*q*Y/s.R, f*B*4*q*X/s.R], 1)
class Sum:
    def __init__(s, *f): s.f = f
    def __call__(s, x): return sum(f(x) for f in s.f)
class Scene:
    def __init__(s, f):
        if isinstance(f, str): s.dir = os.path.dirname(os.path.abspath(f)); f = json.load(open(f))
        s.d = f; s.name, s.kind = f['name'], f['kind']; s.room = np.array(f['room'], float); s.rho0 = float(f.get('rho', 0)); s.bodies = [Body(b) for b in f['bodies']]; s.loads = f['loads']; s.names = [l['name'] for l in s.loads]; s.laws = [Law(l) for l in f.get('laws', [])]; s.welds = f.get('welds', []); s.hold = f.get('hold'); s.old = Field(os.path.join(s.dir, f['old'])) if f.get('old') else None
        if f.get('sheet'): s.old = Sheet(f['sheet']) if s.old is None else Sum(s.old, Sheet(f['sheet']))
    def where(s, x):                               # -1 water, i body
        o = np.full(len(x), -1)
        for i, b in enumerate(s.bodies): o[inpoly(x, b.outline)] = i
        return o
    def mu(s, lab): return np.array([b.stiff for b in s.bodies]+[1.])[lab]
    def rho(s, lab): return np.array([b.rho for b in s.bodies]+[s.rho0])[lab]
    def force(s, j, x, lab):                       # load j at the places x, force per area
        l = s.loads[j]; o = np.zeros((len(x), 2))
        if l['name'] == 'old': return s.rho(lab)[:, None]*s.old(x)
        for p in l['parts']:
            k = lab == p['body']
            for a, b, d in p.get('clip', []): k = k & (a*x[:, 0]+b*x[:, 1] > d)
            k = np.flatnonzero(k)
            if len(k): v = dict(x=x[k, 0], y=x[k, 1]); o[k] += np.stack([ev(e, **v) for e in p['f']], 1)
        return o
