"""chk.py: the skin's way and weight against differences; exact circle; plant"""
import numpy as np, kern as kn, outline as ol, form as fo
rng = np.random.default_rng(0)
def worlds(S, q): M = ol.moved(S, q); return fo.pack(M[:, :4].reshape(-1, 2, 2), M[:, 4], M[:, 5], 1.)
def f(S, x, y, q, v, n9=9):
    A = worlds(S, q); V = np.zeros_like(A); r = A[:, :2]-q[:2]; V[:, :2, 0] = v[0]-v[2]*r[..., 1]; V[:, :2, 1] = v[1]+v[2]*r[..., 0]; D = np.zeros(9); P = np.zeros(9); kn.way(x, y, A, V, D, P, np.zeros((2, 9)), n9); return np.stack([D, P])
for b in ({'R': .8}, {'box': [2., 1.6]}, {'shape': 'half', 'r': .8}, {'shape': 'bullet', 'r': .5, 'l': 1.}, {'shape': 'rbox', 'wh': [2, 1.6], 'r': .25}, {'shape': 'slice', 'w': .5, 'r': 1.2}):
    S = ol.shape(b); q = np.array([4., 3., .3]); v = np.array([.7, -.4, .9]); e = 1e-5; w = 0; w2 = 0; n = 0
    while n < 300:
        x, y = rng.uniform(2, 6), rng.uniform(1, 5); d = ol.dist(ol.moved(S, q), [[x, y]])[0][0]
        if d < .02: continue
        n += 1; a = f(S, x, y, q, v); num = np.zeros_like(a); num[:, 0] = a[:, 0]; g = lambda dx, dy, dt: f(S, x+dx, y+dy, q+dt*v, v)
        num[:, 1] = (g(e, 0, 0)-g(-e, 0, 0))[:, 0]/2/e; num[:, 2] = (g(0, e, 0)-g(0, -e, 0))[:, 0]/2/e; num[:, 3] = (g(e, 0, 0)-g(-e, 0, 0))[:, 1]/2/e; num[:, 4] = (g(0, e, 0)-g(0, -e, 0))[:, 1]/2/e; num[:, 5] = (g(0, e, 0)-g(0, -e, 0))[:, 2]/2/e; num[:, 6:] = (g(0, 0, e)-g(0, 0, -e))[:, [0, 1, 2]]/2/e
        w = max(w, (abs(num-a)/(1+abs(a).max(1, keepdims=True))).max()); A = worlds(S, q); w2 = max(w2, abs(kn.way0(x, y, A)/a[0, 0]-1))
    print(b, 'slopes and rates off by %.1e, way0 %.1e' % (w, w2), 'pieces', len(S))
S = ol.shape({'R': .8}); r = 1.3; A = worlds(S, np.zeros(3)); print('circle:', [kn.way0(r*np.cos(a), r*np.sin(a), A)/((r*r-.64)/1.6)-1 for a in (0., .3, 1.57, 3.14159, 4.)])
S = ol.shape({'box': [2., 1.6]}); A = worlds(S, np.zeros(3)); print('over a side at 1e-2, 1e-4, 1e-6:', [kn.way0(.3, -.8-z, A)/z for z in (1e-2, 1e-4, 1e-6)])
