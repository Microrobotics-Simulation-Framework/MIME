"""ring.py: a round room (a polygon of still straight walls, mean radius R2) in the frozen program. Layout only: nothing of the form or the step is touched."""
import numpy as np, triangle
import form as fm, table as tb
NW = [0]
def room(R2, H, n=None):
    n = n or NW[0] or int(round(96*.25/H)); a = 2*np.pi*np.arange(n)/n; c = R2/((1+(np.pi/n)**2/6)*np.cos(np.pi/n)); P = c+.0+c*np.stack([np.cos(a), np.sin(a)], 1); m = np.full(2, c); ch = 2*c*np.sin(np.pi/n); t = triangle.triangulate(dict(vertices=P, segments=[(i, (i+1) % n) for i in range(n)]), 'pq28YY')
    for _ in range(60):
        V = t['vertices'][t['triangles']]; ar = abs(tb.cr(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]))/2; big = .6*np.minimum(H, ch+.6*(R2-np.hypot(*(V.mean(1)-m).T)))**2
        if (ar <= big*(1+1e-9)).all(): break
        t['triangle_max_area'] = big[:, None]; t.pop('neighbors', None); t = triangle.triangulate(t, 'rpq28YYa')
    G = tb.Grid(t['vertices'], t['triangles']); assert np.allclose(t['vertices'][:n], P); assert G.angle() > 20
    G.skin = np.arange(n); G.skin_side = G.open; G.rim = G.rim_side = np.zeros(0, int); d, g = tb.plain_distance(G.X, P); d[:n] = 0; x = G.X-m; g[:n] = -x[:n]/np.hypot(*x[:n].T)[:, None]; G.depth = d, g; S = fm.Straight(P); return fm.Body(S, G, 1., .5, wall=True), m
def form(bodies, mu, rho, eps, R2, H): r, m = room(R2, H); F = fm.Form([r]+bodies, mu, rho, eps); F.W = (F.b[0].skin.area, 1.); return F, m
