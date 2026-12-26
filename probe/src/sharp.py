"""own reference, unlike the scored method in every part: Fourier grid at rest, fluid and bodies one field, bodies held rigid by their smoothed
volume share (momentum of the overlap handed over exactly). Periodic box; a wall is a thin rigid slab outside 0 < y < 1.
python sharp.py OUT CASE.json KEY N=256 [ns=...]"""
import sys, json, time, numpy as np, scipy.fft as sf
def poly(A, B):
    if B < 0: l = -1.4*A; r = .05; c = l*(1+2*r)/(3*(1+r)); return np.array([[-c, B], [l-c, r*B], [l-c, -r*B], [-c, -B]])
    a = -A; return np.array([[-a, -B], [a, -B], [a, B], [-a, B]])
def dist(u, v, A, B):
    if A > 0: return np.hypot(u, v)-A
    P = poly(A, B); b = np.full(u.shape, 1e9); ins = np.ones(u.shape, bool)
    for k in range(4):
        p = P[k]; e = P[(k+1) % 4]-p; z = np.clip(((u-p[0])*e[0]+(v-p[1])*e[1])/(e@e), 0, 1); b = np.minimum(b, np.hypot(u-p[0]-z*e[0], v-p[1]-z*e[1])); ins &= e[0]*(v-p[1])-e[1]*(u-p[0]) >= 0
    return np.where(ins, -b, b)
def geom(A, B):
    if A > 0: return np.pi*A*A, .5*np.pi*A**4
    P = poly(A, B); Q = np.roll(P, -1, 0); c = P[:, 0]*Q[:, 1]-Q[:, 0]*P[:, 1]; return c.sum()/2, (c[:, None]*(P**2+P*Q+Q**2)).sum()/12
def main(q, N, turns=2., cfl=.4, zeta=1., dtmax=.004, only=0):
    wall = bool(q.get('wall')); pad = N//8 if wall else 0; Nx, Ny = N, N+pad; h = 1/N; Ly = Ny*h; x = (np.arange(Nx)*h)[:, None]+h/2; y = (np.arange(Ny)*h)[None, :]+h/2
    kx = 2*np.pi*sf.fftfreq(Nx, h)[:, None]; ky = 2*np.pi*sf.rfftfreq(Ny, h)[None, :]; k2 = kx**2+ky**2; ik2 = 1/np.where(k2 > 0, k2, 1); F = sf.rfft2; I = lambda a: sf.irfft2(a, (Nx, Ny))
    dea = (np.abs(kx) < 2/3*np.pi/h) & (np.abs(ky) < 2/3*np.pi/h)
    b = np.array(q['bod'], float); nb = len(b); g = [geom(*r[3:5]) for r in b]; rho = q['rho']; al = np.broadcast_to(np.array(q.get('alpha', 0.), float), (nb,)); pos = b[:, :3].copy(); V = np.array([[*d, w] for d, w in zip(q['dV'], q['W'])], float); nu = q['nu']
    H = lambda d: .5*(1-np.sin(np.pi*np.clip(d/(zeta*h), -1, 1)/2)); T = turns*2*np.pi; slab = H(-np.minimum(y-1, Ly-y))*np.ones((Nx, 1)) if wall else None
    def shapes(p, o=0.):
        out = []
        for r, z in zip(b, p):
            rx = x-z[0]; rx = rx-np.round(rx); ry = y-z[1]; ry = ry-Ly*np.round(ry/Ly); rx = np.broadcast_to(rx, (Nx, Ny)); ry = np.broadcast_to(ry, (Nx, Ny)); c, s = np.cos(z[2]), np.sin(z[2]); f = H(dist(c*rx+s*ry, -s*rx+c*ry, r[3], r[4])+o); out.append((f, rx, ry))
        return out
    def put(u, v, S, V, free):
        Vn = V.copy(); du = np.zeros((Nx, Ny)); dv = np.zeros((Nx, Ny))
        for j, (f, rx, ry) in enumerate(S):
            if free:
                fw = f*h*h; a, i = g[j]; m0 = fw.sum()+(rho-1)*a; mx = (fw*rx).sum(); my = (fw*ry).sum(); i0 = (fw*(rx*rx+ry*ry)).sum()+(rho-1)*i; A = np.array([[m0, 0, -my], [0, m0, mx], [-my, mx, i0]])
                r = np.array([(fw*u).sum()+(rho-1)*a*V[j, 0], (fw*v).sum()+(rho-1)*a*V[j, 1], (fw*(rx*v-ry*u)).sum()+(rho-1)*i*V[j, 2]+rho*i*al[j]*dt]); hold = q.get('hold')
                if hold: Vn[j] = np.array([1, 0, 1])*0; s = [0, 2]; Vn[j, s] = np.linalg.solve(A[np.ix_(s, s)], r[s])
                else: Vn[j] = np.linalg.solve(A, r)
            du += f*(Vn[j, 0]-Vn[j, 2]*ry-u); dv += f*(Vn[j, 1]+Vn[j, 2]*rx-v)
        if wall: du -= slab*u; dv -= slab*v
        return u+du, v+dv, Vn
    def proj(a, c): d = (kx*a+ky*c)*ik2; return a-kx*d, c-ky*d
    dt = 0.; S = shapes(pos, zeta*h);  # start: rigid up to the outline, not beyond
    u = np.zeros((Nx, Ny)); v = u.copy()
    for _ in range(400):
        u1, v1, _x = put(u, v, S, V, False); a, c = proj(F(u1), F(v1)); u1 = I(a); v1 = I(c); e = np.abs(u1-u).max(); u, v = u1, v1
        if e < 1e-6: break
    if only: return u, v
    a, c = F(u), F(v); n0 = None; t = 0.; out = [[0., *V.ravel(), *pos.ravel()]]; tn = np.linspace(0, T, 41)[1:]; um = max(np.abs(u).max()+np.abs(v).max(), .3); dt = min(cfl*h/(1.5*um), dtmax); ns = int(np.ceil(T/40/dt)); dt = T/40/ns; E = np.exp(-nu*k2*dt); t0 = time.time()
    for w in range(40):
        for _ in range(ns):
            z = I(1j*(kx*c-ky*a)); n1 = F(v*z)*dea; n2 = F(-u*z)*dea; n1, n2 = proj(n1, n2)
            if n0 is None: n0 = (n1, n2); fa, fb = 1., 0.
            else: fa, fb = 1.5, -.5
            a = E*(a+dt*(fa*n1+fb*E*n0[0])); c = E*(c+dt*(fa*n2+fb*E*n0[1])); n0 = (n1, n2); Vh = V.copy(); pos = pos+dt*V; S = shapes(pos); u1, v1, V = put(I(a), I(c), S, V, True); pos = pos+.5*dt*(V-Vh); a, c = proj(F(u1), F(v1)); u = I(a); v = I(c)
        t += T/40; out.append([t, *V.ravel(), *pos.ravel()])
        if not np.isfinite(V).all(): break
    return dict(N=N, dt=dt, steps=40*ns, V=[[float('%.8g' % z) for z in r] for r in out], sec=round(time.time()-t0, 1))
if __name__ == '__main__':
    q = json.load(open(sys.argv[2]))[sys.argv[3]]; kw = {k: float(v) for k, v in (s.split('=') for s in sys.argv[4:])}; N = int(kw.pop('N', 256)); o = main(q, N, **kw)
    l = json.dumps(dict(key=sys.argv[3], arm=dict(sharp=N, **kw), **o)); open(sys.argv[1], 'a').write(l+'\n'); print(l[-400:])
