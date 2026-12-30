"""plane.py: do forms B (1b) and C (1c) share the fault in the plane? Plus, T, L of soft boxes joined, turned at random, corners written with 12 digits, against the same shape as one outline in the same form.
python plane.py 1b|1c SHAPE FROM TO"""
import sys, warnings, numpy as np, plane1b, plane1c; from scene8 import Scene
F = {'1b': plane1b, '1c': plane1c}[sys.argv[1]]
R = lambda q: np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]); bx = lambda x0, x1, y0, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
t, H_, g, a, b, e = .236, .553, .192, .439, .28, .005
SH = dict(plus=([bx(-t, t, -H_, H_), bx(t, t+2*a, e-g, e+g), bx(-t-2*b, -t, e-g, e+g)], [[-t, -H_], [t, -H_], [t, e-g], [t+2*a, e-g], [t+2*a, e+g], [t, e+g], [t, H_], [-t, H_], [-t, e+g], [-t-2*b, e+g], [-t-2*b, e-g], [-t, e-g]]),
    tee=([bx(-t, t, -H_, H_), bx(t, t+2*a, H_-2*g, H_), bx(-t-2*b, -t, H_-2*g, H_)], [[-t, -H_], [t, -H_], [t, H_-2*g], [t+2*a, H_-2*g], [t+2*a, H_], [-t-2*b, H_], [-t-2*b, H_-2*g], [-t, H_-2*g]]),
    ell=([bx(-t, t, -H_, H_), bx(t, t+2*a, -H_, 2*g-H_)], [[-t, -H_], [t+2*a, -H_], [t+2*a, 2*g-H_], [t, 2*g-H_], [t, H_], [-t, H_]]))
B, O = SH[sys.argv[2]]; O = np.array(O)
def scene(n, P, welds, c):
    c = [float(v) for v in c]; A = float(sum(np.prod(np.ptp(p, 0)) for p in B)); L = [dict(name='x', f=['1/%r' % A, '0']), dict(name='y', f=['0', '1/%r' % A]), dict(name='t', f=['-(y-%r)/%r' % (c[1], A), '(x-%r)/%r' % (c[0], A)]), dict(name='s', f=['(x-%r)/%r' % (c[0], A), '-(y-%r)/%r' % (c[1], A)])]
    Q = [p.tolist() for p in P]; d = dict(name=n, kind='brk', room=[8., 6.], mu=1., rho=0., bodies=[dict(outline=p, rest=p, pose=dict(type='rigid', c=[0., 0.], th=0.), stiff=363., rho=0., K=None) for p in Q], loads=[dict(name=l['name'], parts=[dict(body=i, f=[str(v) for v in l['f']]) for i in range(len(Q))]) for l in L])
    if welds: d['welds'] = welds
    return d
for q in range(int(sys.argv[3]), int(sys.argv[4])):
    r = np.random.default_rng([77, q]); th = r.uniform(.1, 1.5); c = np.array([r.uniform(3.8, 4.2), r.uniform(2.8, 3.2)]); mv = lambda p: np.round(c+p@R(th).T, 12); o = []
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        for n, P, w in (('one', [mv(O)], None), ('joined', [mv(p) for p in B], [[0, k] for k in range(1, len(B))])):
            k = F.solve(Scene(scene(n, P, w, c)), 1.); o.append((np.diag(np.asarray(k['P'])), k.get('n')))
    print(sys.argv[1], sys.argv[2], q, 'joined/one-1 %', np.round(100*(o[1][0]/o[0][0]-1), 2), 'n', o[0][1], o[1][1], 'not-a-number warnings', sum('invalid' in str(v.message) for v in W), flush=True)
