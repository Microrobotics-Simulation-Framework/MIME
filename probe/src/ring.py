"""ring.py: a round room (a polygon of still straight walls, mean radius R2): corners, triangles, depth. Layout only."""
import numpy as np, triangle
import grid as gr
cr = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
NW = [0]
def middle(R2, H): n = NW[0] or int(round(96*.25/H)); return n, R2/((1+(np.pi/n)**2/6)*np.cos(np.pi/n))
def room(R2, H):
    n, c = middle(R2, H); a = 2*np.pi*np.arange(n)/n; P = c+c*np.stack([np.cos(a), np.sin(a)], 1); m = np.full(2, c); ch = 2*c*np.sin(np.pi/n); t = triangle.triangulate(dict(vertices=P, segments=[(i, (i+1) % n) for i in range(n)]), 'pq28YY')
    for _ in range(60):
        V = t['vertices'][t['triangles']]; ar = abs(cr(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]))/2; big = .6*np.minimum(H, ch+.6*(R2-np.hypot(*(V.mean(1)-m).T)))**2
        if (ar <= big*(1+1e-9)).all(): break
        t['triangle_max_area'] = big[:, None]; t.pop('neighbors', None); t = triangle.triangulate(t, 'rpq28YYa')
    G = gr.Grid(t['vertices'], t['triangles']); assert G.angles().min() > 20; d = np.full(len(G.X), np.inf); g = np.zeros_like(G.X)
    for p, q in zip(P, np.roll(P, -1, 0)): z = np.clip((G.X-p)@(q-p)/((q-p)@(q-p)), 0, 1)[:, None]; v = G.X-p-z*(q-p); r = np.hypot(*v.T); k = r < d; d[k] = r[k]; g[k] = v[k]/np.maximum(r[k], 1e-300)[:, None]
    d[:n] = 0; x = G.X-m; g[:n] = -x[:n]/np.hypot(*x[:n].T)[:, None]; return G, d, g, P
