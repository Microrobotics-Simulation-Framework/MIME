"""attack.py: attack tools that know nothing of a form: they take functions. `python attack.py` runs each on a known field, clean and with a planted fault.
books(rows)                 rows of a march: dE + loss - work, ordinary and own, step by step, against the work given
jumps(F, s0, d, n)          F(s) = forces along a slide; what no smooth curve explains: sixth differences at spacing d and d/8. A smooth curve's fall by 8^6, a jump's stay
gradient(E, dE, x)          own slope against central differences 1e-2 .. 1e-6, best of them
flow(u, bodies, q, V, room) slip on skins and walls; flux through closed loops; jumps of u over short lines crossing the whole room; loss summed by my own points
lossof(u, inside, room, h)  mu * integral of |strain|^2 x 2 by differences on my own grid of midpoints, two spacings, for the alarm on the form's own sums"""
import numpy as np, math
def books(R, tol=2e-3):
    o = {}; W = np.array([r['work'] for r in R]); turn = np.mean(abs(W))
    for k in ('E', 'Eown'):
        if k in R[0]: c = np.diff(np.r_[0, [r[k] for r in R]])+np.array([r['loss'] for r in R])-W; o[k] = dict(worst=float(c.max()/turn), at=int(c.argmax()), sum=float(np.clip(c, 0, None).sum()/abs(W).sum()), steps_up=int((c > tol*turn).sum()))
    return o
def jumps(F, s0, d, n=60):
    o = []; b = np.array([(-1)**k*math.comb(6, k) for k in range(7)])
    c = s0
    for h in (d, d/8):                               # a unit step reads (1, 5, 10, 10, 5, 1) / 10; the second pass looks where the first was worst
        Y = np.array([np.ravel(F(c+k*h)) for k in range(n)]); D = abs(np.array([b@Y[i:i+7] for i in range(n-6)])).max(1)/10; o.append(D.max()/abs(Y).max()); c = c+(D.argmax()+3)*h-n*d/16
    return dict(coarse=float(o[0].max()), fine=float(o[1].max()))
def gradient(E, g, x):
    x = np.asarray(x, float); o = []
    for h in 10.**-np.arange(2, 7): D = np.array([(E(x+h*e)-E(x-h*e))/2/h for e in np.eye(len(x))]); o.append(abs(D-np.asarray(g(x))).max()/abs(D).max())
    return float(min(o))
def outline(b, q, n):
    c, s = np.cos(q[2]), np.sin(q[2]); Q = np.array([[c, -s], [s, c]])
    if 'R' in b: a = (np.arange(n)+.37)*2*np.pi/n; X = b['R']*np.stack([np.cos(a), np.sin(a)], 1); return q[:2]+X@Q.T, (X/b['R'])@Q.T
    w, h = np.array(b['box'])/2; t = np.concatenate([np.sort(np.r_[-1+np.geomspace(1e-5, 1, n//8), 1-np.geomspace(1e-5, 1, n//8)])]); z = 0*t; X = np.concatenate([np.stack([w*t, z-h], 1), np.stack([z+w, h*t], 1), np.stack([-w*t, z+h], 1), np.stack([z-w, -h*t], 1)]); N = np.repeat([[0, -1], [1, 0], [0, 1], [-1, 0]], len(t), 0).astype(float); return q[:2]+X@Q.T, N@Q.T
def inside(x, bodies, q, m=0.):
    k = np.zeros(len(x), bool)
    for b, p in zip(bodies, q):
        c, s = np.cos(p[2]), np.sin(p[2]); y = (x-p[:2])@np.array([[c, -s], [s, c]]); k |= np.hypot(*y.T) < b['R']+m if 'R' in b else (abs(y) < np.array(b['box'])/2+m).all(1)
    return k
def flow(u, bodies, q, V, room, off=1e-9, seed=1):
    g = np.random.default_rng(seed); q, V = np.asarray(q, float), np.asarray(V, float); U = max(1e-12, np.hypot(*V[:, :2].T).max(), abs(V[:, 2]).max()); o = {}; sl = []
    for b, p, v in zip(bodies, q, V): X, N = outline(b, p, 400); X = X+off*N; y = X-p[:2]; sl.append(abs(u(X)-v[:2]-v[2]*np.stack([-y[:, 1], y[:, 0]], 1)).max()/U)
    t = (np.arange(300)+.5)/300; W, H = room; X = np.concatenate([np.stack([W*t, 0*t], 1), np.stack([W*t, 0*t+H], 1), np.stack([0*t, H*t], 1), np.stack([0*t+W, H*t], 1)]); o['slip_skins'] = [float(x) for x in sl]; o['slip_walls'] = float(abs(u(X)).max()/U)
    fl = []; gx, gw = np.polynomial.legendre.leggauss(6)
    for _ in range(12):                              # loops round a body or in the open: polygons cut fine
        i = g.integers(len(bodies)); r = 1.15*(bodies[i]['R'] if 'R' in bodies[i] else np.hypot(*bodies[i]['box'])/2) if _ % 2 else g.uniform(.1, .5); c = q[i, :2] if _ % 2 else np.array([g.uniform(r, W-r), g.uniform(r, H-r)]); a = np.linspace(0, 2*np.pi, 801); P = c+r*np.stack([np.cos(a), np.sin(a)], 1)
        if P.min() < 0 or (P > [W, H]).any() or inside(P, bodies, q).any(): continue
        e = np.diff(P, axis=0); X = (P[:-1, None]+e[:, None]*((gx+1)/2)[None, :, None]).reshape(-1, 2); v = u(X).reshape(800, 6, 2); fl.append(abs((np.einsum('eqd,q->ed', v, gw/2)*np.stack([e[:, 1], -e[:, 0]], 1)).sum())/(2*np.pi*r*U))
    o['flux_loops'] = [float(max(fl)) if fl else None, len(fl)]; ju = []
    for _ in range(10):                              # lines across the room: what stays between neighbours as the spacing falls (a kink falls with it, a jump doesn't)
        a, b_ = np.array([0, g.uniform(0, H)]), np.array([W, g.uniform(0, H)]); s = np.linspace(0, 1, 4001)[1:-1]; X = a+(b_-a)*s[:, None]; k = ~inside(X, bodies, q, 1e-6); v = u(X[k]); D = np.where(np.diff(np.flatnonzero(k)) == 1, 1., 0.); d4 = abs(np.diff(np.pad(v, ((2, 2), (0, 0)), 'edge'), 5, axis=0)).max(1) if len(v) > 9 else 0*D; D = D*np.r_[d4, np.zeros(len(D))][:len(D)]; X = X[k]
        for i in {int(z) for c in np.argsort(D)[-4:] for z in range(max(c-1, 0), min(c+2, len(D))) if D[z] > 0}:                  # bisect the steepest pairs
            A, B = X[i], X[i+1]; j = 0
            for _k in range(26): M = (A+B)/2; w = u(np.stack([A, M, B])); A, B = (A, M) if abs(w[1]-w[0]).max() > abs(w[2]-w[1]).max() else (M, B)
            w = u(np.stack([A, B])); ju.append(abs(w[1]-w[0]).max()/U)
    o['jump_of_speed'] = float(max(ju)); return o
def lossof(u, bodies, q, room, h, mu=1., e=1e-5):
    o = []
    for z in (h, h/2):
        X = np.stack(np.meshgrid((np.arange(round(room[0]/z))+.5)*z, (np.arange(round(room[1]/z))+.5)*z, indexing='ij'), -1).reshape(-1, 2); X = X[~inside(X, bodies, q, 2*e)]; X = X[((X > e) & (X < np.array(room)-e)).all(1)]; gx = (u(X+[e, 0])-u(X-[e, 0]))/2/e; gy = (u(X+[0, e])-u(X-[0, e]))/2/e; o.append(float(mu*z*z*(2*gx[:, 0]**2+2*gy[:, 1]**2+(gx[:, 1]+gy[:, 0])**2).sum()))
    return o
if __name__ == '__main__':
    W = H = 4.; S = lambda a, L: (np.sin(np.pi*a/L)**2, np.pi/L*np.sin(2*np.pi*a/L)); B = [dict(R=.5)]; q = [[2., 2., 0.]]; V = [[1., 0, 0]]
    def u(X, jump=0, leak=0, slip=0):               # psi = y-ish near a disc faded to nought: known field, disc glides at speed 1
        x, y = X.T-2; r = np.hypot(x, y); z = np.clip((r-.5)/1.2, 0, 1); f, f1 = 1-z**3*(10-15*z+6*z*z), -30*z*z*(1-z)**2/1.2; v = np.stack([f+y*f1*y/r, -y*f1*x/r], 1); return v*(1+slip*(r < .51)[:, None])+jump*(x > .813)[:, None]*(r > .6)[:, None]*(abs(y) < 1.5)[:, None]*(x < 1.5)[:, None]*[0, 1]+leak*np.stack([x, y], 1)*(r > .52)[:, None]*(r < 1.2)[:, None]
    print('clean', flow(u, B, q, V, (W, H))); print('jump 1e-3', flow(lambda X: u(X, jump=1e-3), B, q, V, (W, H))); print('leak 1e-3', flow(lambda X: u(X, leak=1e-3), B, q, V, (W, H))); print('slip 1e-3', flow(lambda X: u(X, slip=1e-3), B, q, V, (W, H)))
    F = lambda s, j=0.: [np.exp(s), 2+np.sin(3*s)+j*(s > .1234)]; print('slide clean', jumps(F, .1, .001)); print('slide jump 1e-4', jumps(lambda s: F(s, 3e-4), .1, .001), jumps(lambda s: F(s, 3e-4), .1231, .00001))
    E = lambda x: x[0]**3+np.sin(x[1]); G = lambda x: [3*x[0]**2, np.cos(x[1])]; print('gradient clean %.1e, 1e-3 off %.1e' % (gradient(E, G, [1., .3]), gradient(E, lambda x: [G(x)[0]*1.001, G(x)[1]], [1., .3])))
    R = [dict(E=1-.5**k, Eown=1-.5**k, loss=1., work=1+.5**k) for k in range(1, 9)]; R2 = [dict(r) for r in R]; R2[4]['E'] += .05; print('books clean', books(R), 'planted', books(R2)['E']); print('loss', lossof(u, B, q, (W, H), .05))
