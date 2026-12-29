"""the flow that carries: rigid motion of the bodies at their place now + curl of the rest of the old potential read at M(x) = x - sum lift_b(x) (motion of body b so far).
Keeps volume, touches bodies and walls, whatever the functions are."""
import numpy as np, leanb as L
def pulled(S, C, q, sh):
    """-> f(X, p, V): speed at X when the bodies are at p (nb x 3) and move with V; the field belongs to place q"""
    nb = S.nb; D = C.copy(); D[:4*nb] = 0; k0 = C[3*nb:4*nb]; room = S.P[0]
    def f(X, p, V):
        c, s = np.cos(p[:, 2]), np.sin(p[:, 2]); P = [room]+[z@np.array([[c[b], s[b]], [-s[b], c[b]]])+p[b, :2] for b, z in enumerate(sh)]; o = np.zeros((len(X), 2)); todo = L.inpoly(X, room)
        for b in range(nb): m = L.inpoly(X, P[b+1]); y = X[m]-p[b, :2]; o[m] = np.stack([V[b, 0]-V[b, 2]*y[:, 1], V[b, 1]+V[b, 2]*y[:, 0]], 1); todo &= ~m
        i = np.flatnonzero(todo)
        if not len(i): return o
        x = X[i]; seg, cur, sgn = L.sides(P); H, _ = L.shapes(x, seg, cur, nb+1, 1, np.zeros(0), 1., 0, 1); M = x.copy(); J = np.zeros((len(x), 2, 2)); J[:, 0, 0] = J[:, 1, 1] = 1; u = np.zeros((len(x), 2))
        for b in range(nb):
            h, hx, hy = H[:, b+1, 0], H[:, b+1, 1], H[:, b+1, 2]; y = x-p[b, :2]; t = p[b, 2]-q[b, 2]; co, si = np.cos(t), np.sin(t); Y = np.stack([co*y[:, 0]+si*y[:, 1], -si*y[:, 0]+co*y[:, 1]], 1); d = Y+q[b, :2]-x        # where this bit of body was, minus x
            M += h[:, None]*d; J[:, 0] += d[:, 0, None]*np.stack([hx, hy], 1); J[:, 1] += d[:, 1, None]*np.stack([hx, hy], 1); J[:, 0, 0] += h*(co-1); J[:, 0, 1] += h*si; J[:, 1, 0] -= h*si; J[:, 1, 1] += h*(co-1)
            g = V[b, 0]*y[:, 1]-V[b, 1]*y[:, 0]-.5*V[b, 2]*(y**2).sum(1)+k0[b]; u[:, 0] += h*(V[b, 0]-V[b, 2]*y[:, 1])+g*hy; u[:, 1] += h*(V[b, 1]+V[b, 2]*y[:, 0])-g*hx
        w = np.zeros((len(x), 2)); k = L.inpoly(M, room)
        for b in range(nb): k &= ~L.inpoly(M, S.P[b+1])
        f.gone += int((~k).sum())
        if k.any(): w[k] = S.vel(M[k], D)
        px, py = -w[:, 1], w[:, 0]; u[:, 0] += J[:, 0, 1]*px+J[:, 1, 1]*py; u[:, 1] -= J[:, 0, 0]*px+J[:, 1, 0]*py; o[i] = u; return o
    f.gone = 0; return f
