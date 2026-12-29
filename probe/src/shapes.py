import numpy as np
from core import *
def half(n, o): n = np.array(n, float)/np.hypot(*n); return lambda X, Y: jlin(X, Y, n, o)
def pos(a, b):                                     # ramp r with r+^2 = a+^2 b+^2
    p = jmul(a, b); m = (a[0] > 0) & (b[0] > 0); return np.where(m, p, -np.eye(6)[0][:, None])
def ell(a=1.6, t=.6, mode='one'):
    P = [[0, 0], [a, 0], [a, t], [t, t], [t, a], [0, a]]; f = [half((0, -1), (0, 0)), half((1, 0), (a, 0)), half((0, 1), (0, t)), half((1, 0), (t, 0)), half((0, 1), (0, a)), half((-1, 0), (0, 0))]
    P = np.array(P)-a/2; g = [lambda X, Y, h=h: h(X+a/2, Y+a/2) for h in f]
    def one(X, Y):
        q = [h(X, Y) for h in g]; box1 = rinter(rinter(rinter(q[0], q[1]), q[2]), q[5]); box2 = rinter(rinter(rinter(q[0], q[3]), q[4]), q[5]); return [runion(box1, box2)]
    def each(X, Y): return [h(X, Y) for h in g]
    def prod(X, Y): q = each(X, Y); return q+[pos(q[2], q[3])]
    return Shape(P, ramps=dict(one=one, each=each, prod=prod)[mode])
def rotor(R=.4, L=.9, t=.08, n=3, mode='one', m=20):
    th = np.arange(n)*2*np.pi/n+.1; al = np.arcsin(t/2/R); P = []
    for k in th:
        c, s = np.cos(k), np.sin(k); d, e = np.array([c, s]), np.array([-s, c]); P += [R*np.cos(al)*d-t/2*e, (R+L)*d-t/2*e, (R+L)*d+t/2*e, R*np.cos(al)*d+t/2*e]; a = np.linspace(k+al, k+2*np.pi/n-al, m+1)[1:-1]; P += [np.array([R*np.cos(z), R*np.sin(z)]) for z in a]
    def parts(X, Y): return jrad(X, Y, (0, 0), R), [[half((-np.sin(k), np.cos(k)), (-t/2*np.sin(k), t/2*np.cos(k)))(X, Y), half((np.sin(k), -np.cos(k)), (t/2*np.sin(k), -t/2*np.cos(k)))(X, Y), half((np.cos(k), np.sin(k)), ((R+L)*np.cos(k), (R+L)*np.sin(k)))(X, Y), half((-np.cos(k), -np.sin(k)), (0, 0))(X, Y)] for k in th]
    def one(X, Y):
        h, F = parts(X, Y); r = h
        for f in F: r = runion(r, rinter(rinter(f[0], f[1]), rinter(f[2], f[3])))
        return [r]
    def each(X, Y): h, F = parts(X, Y); return [h]+[q for f in F for q in f[:3]]
    def fin(X, Y):                                 # each fin's own way out, and the hub's: 1 + n ramps, + products
        h, F = parts(X, Y); g = [rinter(rinter(f[0], f[1]), rinter(f[2], f[3])) for f in F]; return [h]+g+[pos(h, q) for q in g]
    return Shape(P, box=[[-R-L]*2, [R+L]*2], ramps=dict(one=one, each=each, fin=fin)[mode], curved=True)
def taper(L=3., b=.6, mode='one'):
    P = np.array([[-L/3, -b/2], [2*L/3, 0], [-L/3, b/2]]); f = [half((b/2, -L), P[0]), half((b/2, L), P[2]), half((-1, 0), P[0])]
    one = lambda X, Y: [rinter(rinter(f[0](X, Y), f[1](X, Y)), f[2](X, Y))]; each = lambda X, Y: [h(X, Y) for h in f]; return Shape(P, ramps=dict(one=one, each=each)[mode])
def near(polys, lo, g=.35, hi=.5, extra=()):
    from scipy.spatial import cKDTree
    t = cKDTree(np.concatenate([cap(P, .03) for P in polys])); e = [(np.array(p), r) for p, r in extra]
    def f(x):
        s = lo+g*t.query(x)[0]
        for p, r in e: s = np.minimum(s, r+g*np.hypot(*(x-p).T))
        return np.minimum(hi, s)
    return f
def smoothway(poly, X, Y):
    """jets of d = (half the integral of 1/r^3 over the outline)^(-1/2) (r7ask's repair 1): exact at a flat wall, no crease, one formula"""
    P = np.asarray(poly, float); S = np.zeros((6, len(X))); one = jone(len(X)); inv = lambda a, p: jfun(a, a[0]**p, p*a[0]**(p-1), p*(p-1)*a[0]**(p-2))
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); t = (b-a)/L; n = np.array([t[1], -t[0]]); h = jlin(X, Y, n, a); s1 = jlin(X, Y, -t, a); s2 = jlin(X, Y, -t, b); s1, s2 = -s2, -s1; h2 = jmul(h, h); q1, q2 = h2+jmul(s1, s1), h2+jmul(s2, s2); r1, r2 = inv(q1, -.5), inv(q2, -.5); c1, c2 = jmul(s1, r1), jmul(s2, r2); same = s1[0]*s2[0] > 0; o = np.zeros_like(S)
        k = ~same; o[:, k] = jdiv(c2[:, k]-c1[:, k], h2[:, k]); k = same; o[:, k] = jdiv(jmul((jmul(s2, s2)-jmul(s1, s1))[:, k], jmul(jmul(r1, r1), jmul(r2, r2))[:, k]), (c2+c1)[:, k]); S += o
    return inv(S/2, -.5)
def smoothramps(sh, copies):
    """d^2 outside, 0 inside; with copies also d^2 n1, d^2 n2, n = slope of d (its second slopes by differences)"""
    def f(X, Y):
        i = sh.inside(X, Y) if len(X) > 1 else np.zeros(1, bool); X_, Y_ = np.where(i, 50., X), np.where(i, 50., Y); d = smoothway(sh.poly, X_, Y_); r = np.where(i, 0, jmul(d, d)); o = [('g', r)]
        if copies:
            e = 1e-3*d[0]; q = [(smoothway(sh.poly, X_+a*e, Y_+b*e), smoothway(sh.poly, X_-a*e, Y_-b*e)) for a, b in ((1, 0), (0, 1))]; dx, dy = [(u-v)/(2*e) for u, v in q]
            for k, m in ((1, (1, 3, 4)), (2, (2, 4, 5))): g = np.stack([d[m[0]], d[m[1]], d[m[2]], dx[m[1]], dx[m[2]], dy[m[2]]]); o.append(('g', np.where(i, 0, jmul(r, g))))
        return o
    return f
def smoothshape(sh, copies): return Shape(sh.poly, box=sh.box, ramps=smoothramps(sh, copies), curved=sh.curved)
