"""own reference 2, no lattice functions, no solve: nine-speed Boltzmann lattice at rest (two relaxation times), bodies by links cut at their true place,
force by momentum exchange. python lb.py OUT CASE.json KEY N=256 [ul=.06] [turns=2]"""
import sys, json, time, numpy as np
from numba import njit
from sharp import poly, geom, dist, main as start
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1]); CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1]); W = np.array([4/9]+[1/9]*4+[1/36]*4); OP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
@njit
def eq(i, r, u, v): c = CX[i]*u+CY[i]*v; return W[i]*(r+3*c+4.5*c*c-1.5*(u*u+v*v))
@njit
def inside(u, v, A, P):
    if A > 0: return u*u+v*v < A*A
    for k in range(4):
        k1 = (k+1) % 4
        if (P[k1, 0]-P[k, 0])*(v-P[k, 1])-(P[k1, 1]-P[k, 1])*(u-P[k, 0]) <= 0: return False
    return True
@njit
def hit(u, v, du, dv, A, P):
    """share of the link outside the body, from (u, v) outside to (u+du, v+dv) inside"""
    if A > 0:
        a = du*du+dv*dv; b = u*du+v*dv; c = u*u+v*v-A*A; return min(1., max(0., (-b-np.sqrt(max(b*b-a*c, 0.)))/a))
    t0 = 0.
    for k in range(4):
        k1 = (k+1) % 4; ex = P[k1, 0]-P[k, 0]; ey = P[k1, 1]-P[k, 1]; s0 = ex*(v-P[k, 1])-ey*(u-P[k, 0]); s1 = s0+ex*dv-ey*du
        if s0 <= 0 and s1 > s0: t0 = max(t0, s0/(s0-s1))
    return min(1., max(0., t0))
@njit
def crosses(u, v, du, dv, P):
    """a link that starts and ends outside but passes through a thin body: entry share, or -1"""
    t0 = 0.; t1 = 1.
    for k in range(4):
        k1 = (k+1) % 4; ex = P[k1, 0]-P[k, 0]; ey = P[k1, 1]-P[k, 1]; s0 = ex*(v-P[k, 1])-ey*(u-P[k, 0]); d = ex*dv-ey*du
        if d == 0:
            if s0 <= 0: return -1.
        elif d > 0: t0 = max(t0, -s0/d)
        else: t1 = min(t1, -s0/d)
    return t0 if t1 > t0 else -1.
@njit
def steps(f, g, msk, pos, V, mass, iner, al, bod, PP, R, n, tau, wall, hold, nstep, reg):
    """all in lattice units; msk: 0 fluid, 1+b in body b. f: after collision-free state; deviation density"""
    Nx, Ny = msk.shape; nb = len(pos); wp = 1/tau; wm = 1/(.5+.25/(tau-.5)); F = np.zeros((nb, 3)); m2 = msk.copy()
    for _ in range(nstep):
        for x in range(Nx):
            for y in range(Ny):
                if msk[x, y]: continue
                r = 0.; u = 0.; v = 0.
                for i in range(9): z = f[x, y, i]; r += z; u += z*CX[i]; v += z*CY[i]
                g[x, y, 0] = f[x, y, 0]-wp*(f[x, y, 0]-eq(0, r, u, v))
                if reg:   # keep only the stress part of the departure from equilibrium (odd part and the rest relaxed at once)
                    pxx = 0.; pyy = 0.; pxy = 0.
                    for i in range(1, 9): z = f[x, y, i]-eq(i, r, u, v); pxx += z*CX[i]*CX[i]; pyy += z*CY[i]*CY[i]; pxy += z*CX[i]*CY[i]
                    for i in range(9): g[x, y, i] = eq(i, r, u, v)+(1-wp)*W[i]*4.5*((CX[i]*CX[i]-1/3)*pxx+(CY[i]*CY[i]-1/3)*pyy+2*CX[i]*CY[i]*pxy)
                    continue
                for i in (1, 2, 5, 6):
                    o = OP[i]; a = f[x, y, i]; b = f[x, y, o]; ea = eq(i, r, u, v); eb = eq(o, r, u, v); p = .5*wp*((a+b)-(ea+eb)); m = .5*wm*((a-b)-(ea-eb)); g[x, y, i] = a-p-m; g[x, y, o] = b-p+m
        for x in range(Nx):
            for y in range(Ny):
                if msk[x, y]: continue
                for i in range(9):
                    y1 = y-CY[i]; x1 = (x-CX[i]) % Nx
                    if wall and (y1 < 0 or y1 >= Ny): f[x, y, i] = g[x, y, OP[i]]
                    else: y1 %= Ny; f[x, y, i] = g[x1, y1, i]
        F[:] = 0.
        for b in range(nb):
            c = np.cos(pos[b, 2]); s = np.sin(pos[b, 2]); A = bod[b, 0]; P = PP[b]; r = R[b]+2.5
            for xi in range(int(np.floor(pos[b, 0]-r)), int(np.ceil(pos[b, 0]+r))+1):
                for yi in range(int(np.floor(pos[b, 1]-r)), int(np.ceil(pos[b, 1]+r))+1):
                    if wall and (yi < 0 or yi >= Ny): continue
                    x = xi % Nx; y = yi % Ny
                    if msk[x, y]: continue
                    X = xi+.5-pos[b, 0]; Y = yi+.5-pos[b, 1]; u = c*X+s*Y; v = -s*X+c*Y
                    if A > 0 and u*u+v*v > (A+1.6)**2: continue
                    for i in range(1, 9):
                        x1 = (xi+CX[i]) % Nx; y1 = yi+CY[i]
                        if wall and (y1 < 0 or y1 >= Ny): continue
                        y1 %= Ny; du = c*CX[i]+s*CY[i]; dv = -s*CX[i]+c*CY[i]
                        if msk[x1, y1] == b+1: q = hit(u, v, du, dv, A, P)
                        elif A < 0 and msk[x1, y1] == 0:
                            q = crosses(u, v, du, dv, P)
                            if q < 0: continue
                        else: continue
                        o = OP[i]; ax = X+q*CX[i]; ay = Y+q*CY[i]; uw = V[b, 0]-V[b, 2]*ay; vw = V[b, 1]+V[b, 2]*ax; k = 6*W[i]*(CX[i]*uw+CY[i]*vw)
                        x2 = (x-CX[i]) % Nx; y2 = y-CY[i]; ok = not (wall and (y2 < 0 or y2 >= Ny)); y2 %= Ny; gi = g[x, y, i]
                        if q < .5 and ok and msk[x2, y2] == 0: z = 2*q*gi+(1-2*q)*g[x2, y2, i]-k
                        elif q < .5: z = gi-k
                        else: z = (gi-k)/(2*q)+(1-1/(2*q))*g[x, y, o]
                        f[x, y, o] = z; a1 = gi+W[i]; a2 = z+W[i]; fx = (CX[i]-uw)*a1+(CX[i]+uw)*a2; fy = (CY[i]-vw)*a1+(CY[i]+vw)*a2; F[b, 0] += fx; F[b, 1] += fy; F[b, 2] += ax*fy-ay*fx
        for b in range(nb):
            V0 = V[b].copy(); V[b, 0] += F[b, 0]/mass[b]
            if not hold: V[b, 1] += F[b, 1]/mass[b]
            V[b, 2] += F[b, 2]/iner[b]+al[b]; pos[b] += .5*(V0+V[b])
        for b in range(nb):
            c = np.cos(pos[b, 2]); s = np.sin(pos[b, 2]); A = bod[b, 0]; P = PP[b]; r = R[b]+2.5; ls = 0
            for ps in range(2):
                for xi in range(int(np.floor(pos[b, 0]-r)), int(np.ceil(pos[b, 0]+r))+1):
                    for yi in range(int(np.floor(pos[b, 1]-r)), int(np.ceil(pos[b, 1]+r))+1):
                        if wall and (yi < 0 or yi >= Ny): continue
                        x = xi % Nx; y = yi % Ny; X = xi+.5-pos[b, 0]; Y = yi+.5-pos[b, 1]; q = inside(c*X+s*Y, -s*X+c*Y, A, P)
                        if ps == 0:
                            if q and msk[x, y] == 0: m2[x, y] = b+1; msk[x, y] = b+1
                            elif not q and msk[x, y] == b+1: m2[x, y] = -1
                        elif m2[x, y] == -1:
                            rr = 0.; nn = 0
                            for i in range(1, 9):
                                y1 = yi+CY[i]; x1 = (xi+CX[i]) % Nx
                                if wall and (y1 < 0 or y1 >= Ny): continue
                                y1 %= Ny
                                if msk[x1, y1] == 0 and m2[x1, y1] == 0:
                                    for j in range(9): rr += f[x1, y1, j]
                                    nn += 1
                            if nn: rr /= nn
                            uw = V[b, 0]-V[b, 2]*Y; vw = V[b, 1]+V[b, 2]*X
                            for j in range(9): f[x, y, j] = eq(j, rr, uw, vw)
                            msk[x, y] = 0; m2[x, y] = 0
    return
def main(q, N, turns=2., ul=.06, reg=1):
    wall = bool(q.get('wall')); b = np.array(q['bod'], float); nb = len(b); h = 1/N; V = np.array([[*d, w] for d, w in zip(q['dV'], q['W'])], float); al = np.broadcast_to(np.array(q.get('alpha', 0.), float), (nb,)); nu = q['nu']
    R = np.array([r[3] if r[3] > 0 else np.abs(np.hypot(*poly(r[3], r[4]).T)).max() for r in b]); um = max((np.hypot(V[:, 0], V[:, 1])+np.maximum(np.abs(V[:, 2]), .3)*R).max(), .05); dt = ul*h/um
    if nu*dt/h**2 > .5: dt = .5*h*h/nu
    T = turns*2*np.pi; ns = int(np.ceil(T/40/dt)); dt = T/40/ns; tau = .5+3*nu*dt/h**2
    x = (np.arange(N)+.5)*h; X, Y = np.meshgrid(x, x, indexing='ij'); u, v = start(q, N, only=1); u = u[:N, :N]*dt/h; v = v[:N, :N]*dt/h; msk = np.zeros((N, N), np.int64)
    for j, r in enumerate(b):
        rx = X-r[0]; rx -= np.round(rx); ry = Y-r[1]; ry -= 0 if wall else np.round(ry); c, s = np.cos(r[2]), np.sin(r[2]); msk[dist(c*rx+s*ry, -s*rx+c*ry, r[3], r[4]) < 0] = j+1
    f = np.stack([W[i]*(3*(CX[i]*u+CY[i]*v)+4.5*(CX[i]*u+CY[i]*v)**2-1.5*(u*u+v*v)) for i in range(9)], -1); g = f.copy(); L = np.array([1/h, 1/h, 1.]); pos = b[:, :3]*L; VV = V*L*dt; ge = np.array([geom(*r[3:5]) for r in b]); ms = q['rho']*ge[:, 0]/h**2; ii = q['rho']*ge[:, 1]/h**4
    out = [[0., *V.ravel(), *b[:, :3].ravel()]]; t0 = time.time()
    for k in range(40):
        steps(f, g, msk, pos, VV, ms, ii, al*dt*dt, b[:, 3:5]/h, np.array([poly(*r[3:5])/h if r[3] < 0 else np.zeros((4, 2)) for r in b]), R/h, N, tau, wall, bool(q.get('hold')), ns, int(reg)); out.append([(k+1)*T/40, *(VV/L/dt).ravel(), *(pos/L).ravel()])
        if not np.isfinite(VV).all() or np.abs(VV[:, :2]).max() > .5: break
    return dict(N=N, dt=dt, tau=tau, steps=40*ns, V=[[float('%.8g' % z) for z in r] for r in out], sec=round(time.time()-t0, 1))
if __name__ == '__main__':
    q = json.load(open(sys.argv[2]))[sys.argv[3]]; kw = {k: float(v) for k, v in (s.split('=') for s in sys.argv[4:])}; N = int(kw.pop('N', 256)); o = main(q, N, **kw)
    l = json.dumps(dict(key=sys.argv[3], arm=dict(lb=N, **kw), **o)); open(sys.argv[1], 'a').write(l+'\n'); print(l[-400:])
