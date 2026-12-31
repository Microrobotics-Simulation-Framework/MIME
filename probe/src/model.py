"""Free round bodies with closed film laws (own model, R10ATM). A body's numbers: z = (c, U, V, w):
psi = c + U (y - yb) - V (x - xb) - w |p - pb|^2 / 2. Film loss = int 12 (D - u h/2)^2 / h^3 + u^2 / h ds,
D = difference of the two potentials on i's skin (the through-flow), u = sliding speed. Viscosity 1."""
import numpy as np
from scipy.integrate import solve_ivp
np.seterr(all="ignore"); W, H = 8., 6.
GX, GW = np.polynomial.legendre.leggauss(48)
WALLS = [((0., 1.), 0.), ((0., -1.), -H), ((1., 0.), 0.), ((-1., 0.), -W)]   # n.p - q = distance

class Sys:
    def __init__(s, R, rho, rb=1., push=None, mc=1., kc=1.5, kU=30.):
        s.R = np.array(R, float); s.n = len(R); s.rho = rho
        m = rho*np.pi*s.R**2*(1 + rb); J = rho*rb*np.pi*s.R**4/2 + rho*.05
        s.M = np.concatenate([[rho*mc + 1e-9, a, a, j] for a, j in zip(m, J)])
        s.Kr = np.concatenate([[kc, kU, kU, 4*np.pi*r*r] for r in s.R])
        s.f = np.zeros(4*s.n)
        if push is not None:
            for b in range(s.n): s.f[4*b+1:4*b+4] = push[b]
        s.B = np.zeros((4*s.n, s.n)); s.B[4*np.arange(s.n), np.arange(s.n)] = 1
        s.iP = np.concatenate([[4*b+1, 4*b+2] for b in range(s.n)])
    def pairs(s, P):
        P = P.reshape(-1, 2); out = []
        for i in range(s.n):
            for j in range(i):
                r = P[i]-P[j]; d = np.hypot(*r); out.append((i, j, d - s.R[i]-s.R[j], r/d, d))
            for k, (n, q) in enumerate(WALLS):
                out.append((i, -1-k, np.dot(n, P[i]) - q - s.R[i], np.array(n), np.inf))
        return out
    def gaps(s, P): return np.array([a[2] for a in s.pairs(P)])
    def K(s, P):
        K = np.diag(s.Kr.copy()); L = [np.diag(s.Kr**.5)]; PP = P.reshape(-1, 2)
        for i, j, g, n, d in s.pairs(P):
            Ri = s.R[i]; Re = Ri if j < 0 else Ri*s.R[j]/(Ri+s.R[j])
            if g > 1.: continue
            g = max(g, 1e-9)                        # only for trials of the tiny-step truth that overlap
            t = np.array([n[1], -n[0]]); a = np.sqrt(2*Re*g); pm = np.arctan(.8*Re/a)
            ph = GX*pm; S = a*np.tan(ph); w = GW*pm*a/np.cos(ph)**2; al = S/Ri
            e = -n[None]*np.cos(al)[:, None] + t[None]*np.sin(al)[:, None]; p = PP[i]+Ri*e
            if j < 0: h = p@n - WALLS[-1-j][1]; nl = np.repeat(n[None], len(p), 0)
            else: q = p-PP[j]; l = np.hypot(q[:, 0], q[:, 1]); h = l-s.R[j]; nl = q/l[:, None]
            tl = np.stack([nl[:, 1], -nl[:, 0]], 1)
            D = np.zeros((len(p), 4*s.n)); u = np.zeros_like(D)
            for b, sg in ((i, 1.), (j, -1.)):
                if b < 0: continue
                r = p-PP[b]; o = np.ones(len(p)); z = 0*o
                D[:, 4*b:4*b+4] += sg*np.stack([o, r[:, 1], -r[:, 0], -(r**2).sum(1)/2], 1)
                u[:, 4*b:4*b+4] += sg*np.stack([z, tl[:, 0], tl[:, 1], -r[:, 1]*tl[:, 0]+r[:, 0]*tl[:, 1]], 1)
            h = np.maximum(h, 1e-9); c = D-u*h[:, None]/2
            K += (c*(12*w/h**3)[:, None]).T@c + (u*(w/h)[:, None]).T@u
            L += [c*(12*w/h**3)[:, None]**.5, u*(w/h)[:, None]**.5]
            # smooth fade of the film law to nothing between gap .7 and 1 is left out: films that wide are 1e-3 of the rest
        s.L = np.concatenate(L); return K

def G(K, B): return np.linalg.solve(B.T@K@B, B.T@K)
def mean(rule, K1, K0, B):
    if rule == 'end': return K1
    if rule == 'half':
        T = np.eye(len(K1)) - B@(G(K0, B)-G(K1, B)); return (K1+T.T@K0@T)/2
    if rule == 'half_noT': return (K1+K0)/2
    if rule == 'start': return K0
    raise ValueError(rule)

QR = False
class NoAnswer(Exception): pass

def step(s, P0, x0, dt, rule, guess=None, K0=None, solver='newton', tol=1e-7, info=None, tries=8):
    """tries: before 'no answer' is said, other first guesses are tried"""
    rng = np.random.default_rng(1); err = None
    for k in range(tries if guess is None else 1):
        gg = guess
        if k: gg = P0+dt*x0[s.iP]*rng.uniform(0, 1.2)+rng.normal(size=len(P0))*rng.choice([.03, .3])*np.abs(dt*x0[s.iP]).max()
        if gg is not None and (s.gaps(gg) <= 0).any(): continue
        try: return step1(s, P0, x0, dt, rule, gg, K0, solver, tol, info)
        except (NoAnswer, np.linalg.LinAlgError) as e: err = err or e
    raise NoAnswer(str(err))

def step1(s, P0, x0, dt, rule, guess=None, K0=None, solver='newton', tol=1e-7, info=None):
    """end places as unknowns: P1 = P0 + dt x(P1)"""
    if QR: K0 = s.K(P0); L0 = s.L
    K0 = s.K(P0) if K0 is None else K0; runs = [0]; rhs = s.M*x0+dt*s.f
    def ev(P):
        runs[0] += 1
        K1 = s.K(P)
        if QR:                                      # friction as sums of squares: keeps its digits at gaps of 1e-5 and below
            L1 = s.L; g = lambda L: np.linalg.lstsq(L@s.B, L, rcond=None)[0]
            R = L1 if rule == 'end' else np.concatenate([L1, L0@(np.eye(len(K1))-s.B@(g(L0)-g(L1)))])*.5**.5
            q, r_ = np.linalg.qr(np.concatenate([np.diag(s.M**.5), dt**.5*R])); x = np.linalg.solve(r_, q[:len(s.M)].T@(rhs/s.M**.5))
        else: x = np.linalg.solve(np.diag(s.M)+dt*mean(rule, K1, K0, s.B), rhs)
        return P-P0-dt*x[s.iP], x
    g0 = s.gaps(P0); P = P0+dt*x0[s.iP] if guess is None else guess.copy(); base = P0
    k = 0
    while (s.gaps(P) < .1*g0).any() and guess is None:
        P = P0+.5*(P-P0); k += 1
    r, x = ev(P); J = None; way = max(np.abs(dt*x0[s.iP]).max(), 1e-9)
    if solver == 'free': J = np.eye(len(P))
    if solver == 'carry': J = getattr(s, 'J', None); J = np.eye(len(P)) if J is None else J.copy()
    for it in range(40):
        gm = s.gaps(P).min()
        if gm < 1e-11: break
        if solver == 'newton' or (solver == 'keep' and (J is None or fresh)):
            e = min(1e-7, 1e-5*gm); J = np.array([(ev(P+e*v)[0]-ev(P-e*v)[0])/(2*e) for v in np.eye(len(P))]).T
        dP = -np.linalg.solve(J, r)
        if np.abs(dP).max() < tol*way+1e-15 and np.abs(dP).max() < 1e-6*gm:
            if info is not None: info.update(runs=runs[0], its=it)
            s.J = J
            return P+dP, x
        a = 1.; g = s.gaps(P)
        while (s.gaps(P+a*dP) < .1*g).any(): a *= .5
        r1, x1 = ev(P+a*dP)
        if solver == 'newton':
            for _ in range(12):
                if np.linalg.norm(r1) < (1-1e-4*a)*np.linalg.norm(r): break
                a *= .5; r1, x1 = ev(P+a*dP)
        d = a*dP; g1 = s.gaps(P+d); fresh = (np.abs(g1/g-1) > .01).any()
        if solver in ('free', 'keep', 'carry'): J = J+np.outer(r1-r-J@d, d)/(d@d)
        P = P+d; r, x = r1, x1
    raise NoAnswer(f'gap {gm:.2e} leftover {np.abs(r).max()/way:.1e}')

def bend(s, P0, P1):
    """A = what a straight way adds to each gap by curvature; walls 0"""
    o = []
    for (i, j, g, n, d), (_, _, g1, n1, d1) in zip(s.pairs(P0), s.pairs(P1)):
        if j < 0: o.append(0.); continue
        v = (P1-P0).reshape(-1, 2); w = v[i]-v[j]; o.append((w@w)/(d+d1))
    return np.array(o)

def march(s, P0, x0, dt, t1, rule, halve=4, first=False, solver='newton', log=None):
    """first: also halve when A > the gap at the start"""
    P, x, t = np.array(P0, float).ravel(), np.array(x0, float).ravel(), 0.; K0 = s.K(P); out = [(t, P.copy(), x.copy())]
    nh = 0; runs = []; ratio = 0.; loss = 0.; pinch = 0.
    def go(P, x, K0, dt, lev):
        nonlocal nh, ratio, pinch
        try:
            info = {}; P1, x1 = step(s, P, x, dt, rule, K0=K0, info=info, solver=solver)
            A = bend(s, P, P1); rr = (A/s.gaps(P)).max()
            if first and rr > 1: raise NoAnswer('A > gap')
            ratio = max(ratio, rr); runs.append(info['runs']); K1 = s.K(P1)
            return P1, x1, K1
        except NoAnswer as e:
            if lev >= halve: raise
            nh += 1; P1, x1, K1 = go(P, x, K0, dt/2, lev+1); return go(P1, x1, K1, dt/2, lev+1)
    n = int(round(t1/dt)); stop = None
    for k in range(n):
        try: P, x, K0 = go(P, x, K0, dt, 0)
        except NoAnswer as e: stop = (round((k+1)*dt, 6), str(e)); break
        out.append(((k+1)*dt, P.copy(), x.copy()))
    return dict(out=out, stop=stop, halvings=nh, runs=runs, ratio=ratio)

def truth(s, P0, x0, t1, ts, rtol=1e-7):
    """the exact motion: Radau with its slope given (places by steps of 1e-4 of the least gap)"""
    n = 2*s.n; X = np.zeros((n, 4*s.n)); X[np.arange(n), s.iP] = 1
    def acc(P, v): return (s.f-s.K(P)@v)/s.M
    def f(t, y): return np.concatenate([y[n:][s.iP], acc(y[:n], y[n:])])
    def jac(t, y):
        P, v = y[:n], y[n:]; e = 1e-4*max(s.gaps(P).min(), 1e-9); A = np.array([(acc(P+e*q, v)-acc(P-e*q, v))/(2*e) for q in np.eye(n)]).T
        return np.block([[np.zeros((n, n)), X], [A, -s.K(P)/s.M[:, None]]])
    q = solve_ivp(f, (0, t1), np.concatenate([np.ravel(P0), np.ravel(x0)]), method='Radau', rtol=rtol, atol=1e-10, t_eval=ts, jac=jac)
    return q.y[:n].T, q.y[n:].T

def start(P, v, w=None):
    x = np.zeros((len(P), 4)); x[:, 1:3] = v
    if w is not None: x[:, 3] = w
    return x
def quiet(s, P, x):
    """constants at rest: least friction for the given speeds"""
    K = s.K(np.ravel(P)); x = np.ravel(x).copy(); x -= s.B@(G(K, s.B)@x); return x
def energy(s, x): return (s.M*x*x).sum()/2
