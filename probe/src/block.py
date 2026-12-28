"""Soft block alone in empty space (plane, constant volume). Polynomial stream function, points that live with the matter.
Rules: M = middle rule (stress from the mean stretch, matter moved by the implicit middle map), N = carried stretch plus first change, one pass, L = straight-line map."""
import sys, json, math, numpy as np
def basis(X, c, p, s):
    """speeds (2, n, m) and slopes (2, 2, n, m): v = (psi_y, -psi_x)"""
    x, y = ((X-c)/s).T; P = lambda t, n, k: np.zeros_like(t) if n < k else math.perm(n, k)*t**(n-k); ij = [(i, d-i) for d in range(1, p+1) for i in range(d+1)]
    f = lambda a, b: np.stack([P(x, i, a)*P(y, j, b) for i, j in ij], 1); fx, fy, fxx, fxy, fyy = f(1, 0), f(0, 1), f(2, 0)/s, f(1, 1)/s, f(0, 2)/s
    return np.stack([fy, -fx]), np.stack([np.stack([fxy, fyy]), np.stack([-fxx, -fxy])])
I2 = np.eye(2)
def inv(A): d = A[:, 0, 0]*A[:, 1, 1]-A[:, 0, 1]*A[:, 1, 0]; return np.stack([np.stack([A[:, 1, 1], -A[:, 0, 1]], 1), np.stack([-A[:, 1, 0], A[:, 0, 0]], 1)], 1)/d[:, None, None]
def law(kind, m):
    """stored energy as a function of I = |F|^2, and its mean slope between two values"""
    if kind == 'neo': return lambda I: .5*m*(I-2), lambda a, b: np.full(len(a), .5*m)
    return lambda I: .5*m*(I-2)+.25*m*(I-2)**2, lambda a, b: .5*m+.25*m*(a+b-4)           # stiffens with stretch
class Block:
    def __init__(s, half, F0, m, rho=1., n=12, p=6, kind='neo', eta=0.):
        g, w = np.polynomial.legendre.leggauss(n); X, Y = np.meshgrid(g*half[0], g*half[1], indexing='ij'); s.V = (np.outer(w, w)*half[0]*half[1]).ravel(); X = np.stack([X.ravel(), Y.ravel()], 1); s.x = X@np.asarray(F0).T; s.F = np.repeat(np.asarray(F0, float)[None], len(X), 0); s.W, s.Wm = law(kind, m); s.rho, s.p, s.eta, s.L = rho, p, eta, max(half); s.u = np.zeros_like(X)
    def E(s): return .5*s.rho*float(s.V@(s.u**2).sum(1)), float(s.V@s.W((s.F**2).sum((1, 2))))
    def turn(s): c = s.V@s.x/s.V.sum(); y = s.x-c; return s.rho*float(s.V@(y[:, 0]*s.u[:, 1]-y[:, 1]*s.u[:, 0]))
    def brick(s, T, mirror, es, rule='M', it=60, tol=1e-13, fix=None):
        """T: length; mirror: speed at the middle then doubled; es: share of the spring read at the end. fix: told speed field (books of one step only)"""
        V, w = s.V, s.u; a = s.rho/(T/2 if mirror else T); u = w.copy(); G = np.zeros((len(V), 2, 2)); I0 = (s.F**2).sum((1, 2)); W0 = s.W(I0); r = {}; z0 = None
        for k in range(it if rule != 'N' else 1):
            A = T/2*G; J = inv(I2-A); xm = s.x+T/2*u if rule != 'N' else s.x; Fm = J@s.F if rule == 'M' else s.F if rule == 'N' else s.F+A@s.F; F1 = 2*Fm-s.F; q = 2*s.Wm(I0, (F1**2).sum((1, 2))); B = np.einsum('n,nij,nkj->nik', q, Fm, Fm); vt = T*np.trace(B, axis1=1, axis2=2)/4*(1+(es if rule == 'M' else 1.)); tan = vt
            c = V@xm/V.sum(); N, H = basis(xm, c, s.p, s.L); D = H+H.transpose(1, 0, 2, 3); Dk = G+G.transpose(0, 2, 1); K = a*np.einsum('dni,n,dnj->ij', N, V, N)+.5*np.einsum('abni,n,abnj->ij', D, V*(tan+s.eta), D)
            Se = B+(es*T*np.trace(B, axis1=1, axis2=2)/4)[:, None, None]*Dk if rule == 'M' else B
            f = a*np.einsum('dni,n,nd->i', N, V, w)-np.einsum('abni,n,nab->i', H, V, Se)+.5*np.einsum('abni,n,nab->i', D, V*(tan if rule == 'M' else 0*tan), Dk)
            if rule == 'L': f = a*np.einsum('dni,n,nd->i', N, V, w); L_ = np.einsum('n,nij,nkj->nik', q, s.F, s.F); f -= np.einsum('abni,n,nab->i', H, V, L_); K = a*np.einsum('dni,n,dnj->ij', N, V, N)+T*np.einsum('abni,n,nbc,acnj->ij', H, V, L_, H)+.5*s.eta*np.einsum('abni,n,abnj->ij', D, V, D)
            d = np.sqrt(np.diag(K)); z = np.linalg.solve(K/d/d[:, None], f/d)/d if fix is None else fix(c, s.L); un = np.einsum('dni,i->nd', N, z); Gn = np.einsum('abni,i->nab', H, z); ch = np.abs(un-u).max()/(np.abs(un).max()+1e-300); u, G = un, Gn; r['it'] = k+1; r['ch'] = ch
            if ch < tol: break
        A = T/2*G; J = inv(I2-A)
        if rule == 'L': F1 = s.F+T*G@s.F; x1 = s.x+T*u; S = B+0; S = np.einsum('n,nij,nkj->nik', q, s.F+T*G@s.F, s.F)
        else:
            F1 = 2*J@s.F-s.F; x1 = s.x+T*u; S = B+(T*np.trace(B, axis1=1, axis2=2)/4)[:, None, None]*(G+G.transpose(0, 2, 1))*(1. if rule == 'N' else es)
            if rule == 'M': Fm = J@s.F; q = 2*s.Wm(I0, (F1**2).sum((1, 2))); B = np.einsum('n,nij,nkj->nik', q, Fm, Fm); S = B+(es*T*np.trace(B, axis1=1, axis2=2)/4)[:, None, None]*(G+G.transpose(0, 2, 1))
        r['book'] = T*float(np.einsum('n,nij,nij->', V, S, G)); s.F = F1; s.x = x1; s.u = 2*u-w if mirror else u; K0 = .5*s.rho*float(V@(w**2).sum(1)); K1 = .5*s.rho*float(V@(s.u**2).sum(1)); Dk = G+G.transpose(0, 2, 1); r['miss'] = K1-K0+float(V@(s.W((F1**2).sum((1, 2)))-W0))+(0 if mirror else .5*s.rho*float(V@((u-w)**2).sum(1)))+T*float(V@((es*T*np.trace(B, axis1=1, axis2=2)/4+s.eta)*(Dk**2).sum((1, 2))/2)); r['dW'] = float(V@(s.W((F1**2).sum((1, 2)))-W0)); return r
    def step(s, dt, e, es=1., rule='M', **k):
        r = []
        if e < 1: r.append(s.brick((1-e)*dt, True, 0., rule, **k))
        r.append(s.brick(e*dt, False, es, rule, **k)); return r
def one():
    """false energy of one told step, share of m V a^2"""
    o = []
    for kind in ('neo', 'stiffening'):
        for st in (1., 1.5):
            for a in (.01, .1, .5):
                for rule in 'NM':
                    g = np.random.default_rng(1); z = g.normal(size=27); z[:2] = 0
                    def fix(c, L, z=z): return z*k
                    k = 1.; b = Block((.5, .15), np.diag([st, 1/st]), 1., kind=kind); N, H = basis(b.x, 0*b.x[0], 6, b.L); G = np.einsum('abni,i->nab', H, z); D = .5*(G+G.transpose(0, 2, 1)); k = a/math.sqrt(float(b.V@(D**2).sum((1, 2)))/2/b.V.sum()); r = b.brick(1., False, 0., rule, it=200, fix=fix, tol=1e-15); o.append((kind, st, a, rule, (r['dW']-r['book'])/(b.V.sum()*a*a), r['it'])); print(*o[-1], flush=True)
def spin(m, e, rule, n=200, turns=1., st=1.2, w=2*math.pi, kind='neo', es=1., eta=0., half=(.5, .15)):
    t = .3; R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); b = Block(half, R@np.diag([st, 1/st]), m, kind=kind, eta=eta); b.u = w*np.stack([-b.x[:, 1], b.x[:, 0]], 1); E0 = sum(b.E()); L0 = b.turn(); E = E0; up = -9.; it = 0; gap = 0.; ch = 0.; ang = 0.; dt = 2*math.pi/w/n
    for i in range(int(round(n*turns))):
        c0 = b.x-b.V@b.x/b.V.sum(); r = b.step(dt, e, es, rule); c1 = b.x-b.V@b.x/b.V.sum(); ang += math.atan2(b.V@(c0[:, 0]*c1[:, 1]-c0[:, 1]*c1[:, 0]), b.V@(c0*c1).sum(1)); En = sum(b.E()); up = max(up, (En-E)/E0); E = En; it = max(it, max(q['it'] for q in r)); gap = max(gap, max(abs(q['miss']) for q in r)/E0); ch = max(ch, max(q['ch'] for q in r))
        if not np.isfinite(E) or E > 1e3*E0: return dict(m=m, e=e, rule=rule, n=n, broke=i)
    J = np.linalg.det(b.F); return dict(m=m, e=e, rule=rule, n=n, E=E/E0, Kend=b.E()[0]/E0, up=up, false=gap, turn=b.turn()/L0, angle=ang, det=float(abs(J-1).max()), it=it, ch=ch)
if __name__ == '__main__':
    if sys.argv[1] == 'one': one()
    else:
        k = dict(z.split('=') for z in sys.argv[2:]); o = []
        for m in k['m'].split(','):
            for re in k['r'].split(','):
                for n in k.get('n', '200').split(','):
                    z = spin(float(m), float(re[1:]), re[0], int(n), st=float(k.get('st', 1.2)), kind=k.get('kind', 'neo')); o.append(z); print({k_: (float('%.4g' % v) if isinstance(v, float) else v) for k_, v in z.items()}, flush=True); json.dump(o, open(sys.argv[1], 'w'))
