"""gen3s.py: fresh SOFT and JOINED single-step scenes in 3-D, in the format of scene3.py.
python gen3s.py KIND SEED [KIND SEED ...]  -> scenes3/KIND-SEED.json; kinds block, sheet, low, joined, press. Seeds under 1000 are practice, 1000 and more the scorers'.
Even seeds: mirror image in the plane y = 3 (the reference then needs half the room); odd seeds: turned about any axis, no symmetry (bent sheets always have it)."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); Z = [[0.]*3]*3
def rotm(axis, a): n = np.array(axis, float); n = n/np.linalg.norm(n); X = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]); return np.eye(3)+np.sin(a)*X+(1-np.cos(a))*X@X
def body(name, shape, ratio, c, rho, half, **k): return dict(name=name, shape=shape, ratio=ratio, c=[round(float(v), 12) for v in c], rho=float(rho), half=[float(v) for v in half], **{a: (np.asarray(v).tolist() if a == 'Q' else float(v)) for a, v in k.items()})
def part(b, f=(0, 0, 0), M=Z, box=None):           # total force f (and M (x - c)) spread evenly over a box of the body, given in the body's own coordinates
    h = np.array(b['half']); B = np.array([-h, h] if box is None else box, float); v = np.prod(B[1]-B[0]); return dict(on=b['name'], box=B.tolist(), f0=(np.array(f, float)/v).tolist(), A=(np.array(M, float)/v).tolist(), c=b['c'])
E = np.eye(3); cross = lambda e: [[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]]
def six(b, n): return [dict(name='%s_push_%s' % (n, a), parts=[part(b, E[i])]) for i, a in enumerate('xyz')]+[dict(name='%s_turn_%s' % (n, a), parts=[part(b, M=cross(E[i]))]) for i, a in enumerate('xyz')]
def inner(b, n):                                   # loads that only change the shape, and one on a corner piece
    h = np.array(b['half']); return [dict(name=n+'_shear_xz', parts=[part(b, M=[[0, 0, 1], [0, 0, 0], [1, 0, 0]])]), dict(name=n+'_shear_xy', parts=[part(b, M=[[0, 1, 0], [1, 0, 0], [0, 0, 0]])]), dict(name=n+'_stretch', parts=[part(b, M=np.diag([-1, -1, 2]))]), dict(name=n+'_corner', parts=[part(b, E[0], box=[(0, -h[1], 0), h])])]
def ends(b, n):                                    # a sheet's bending, pulling, twisting: thirds of its length
    a, w, t = b['half']; k = a/2; l, m, r = [(-a, -w, -t), (-k, w, t)], [(-k, -w, -t), (k, w, t)], [(k, -w, -t), (a, w, t)]; L = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]
    return [dict(name=n+'_bend', parts=[part(b, .5*E[2], box=l), part(b, -E[2], box=m), part(b, .5*E[2], box=r)]), dict(name=n+'_pull', parts=[part(b, -E[0], box=l), part(b, E[0], box=r)]), dict(name=n+'_twist', parts=[part(b, M=-np.array(L), box=l), part(b, M=L, box=r)])]
def scene(name, kind, B, L, al, **k): return dict(name=name, kind=kind, room=[8., 6., 6.], al=float(al), bodies=B, loads=L, **k)
def make(kind, seed):
    r = np.random.default_rng([838, seed, ('block', 'sheet', 'low', 'joined', 'press').index(kind)]); u = lambda a, b: round(float(r.uniform(a, b)), 3); even = seed % 2 == 0; sig = lambda v: float('%.3g' % v); n = '%s-%d' % (kind, seed)
    al = sig(10**r.uniform(1.5, 2.5 if kind in ('sheet', 'low') else 3)) if r.random() < .33 else 0.; R = sig(10**r.uniform(1.3, 4)); c = np.array([u(3.6, 4.4), 3. if even else u(2.85, 3.15), u(2.8, 3.2)]); turn = lambda t: rotm((0, 1, 0), u(-t, t)) if even else rotm(r.standard_normal(3), u(.1, t))
    if kind == 'block': b = body('block', 'box', R, c, al, (u(.8, 1.2), u(.6, .95), u(.5, .7)), Q=turn(.7)); return scene(n, kind, [b], six(b, 'block')+inner(b, 'block'), al)
    if kind == 'sheet': c[1] = 3; b = body('sheet', 'bent', R, c-[0, 0, .2], al, (u(1.5, 2.1), u(1.1, 1.6), u(.03, .06)), Rad=u(2.2, 4.5)); return scene(n, kind, [b], six(b, 'sheet')+ends(b, 'sheet'), al)
    if kind == 'low':
        g = sig(10**r.uniform(-1.2, -.6))
        if r.random() < .5: t = u(.03, .06); b = body('sheet', 'bent', R, (c[0], 3, g+t), al, (u(1.5, 2.1), u(1.1, 1.6), t), Rad=u(2.2, 4.5)); return scene(n, kind, [b], six(b, 'sheet')+ends(b, 'sheet'), al, gap=g)
        h = np.array([u(.8, 1.2), u(.6, .95), u(.5, .7)]); Q = turn(.3); b = body('block', 'box', R, (c[0], c[1], g+abs(Q)[2]@h), al, h, Q=Q); return scene(n, kind, [b], six(b, 'block')+inner(b, 'block'), al, gap=g)
    if kind == 'joined':
        a, w, h, L, W, t = u(.35, .6), u(.45, .7), u(.35, .55), u(.7, 1.2), u(.3, .6), u(.08, .22); W = min(W, round(w-.05, 3)); Q = turn(.6); z = u(-.8, .8)*(h-t); y = 0. if even else u(-.9, .9)*(w-W); m = c-Q@np.array([.4*L, 0, 0]); H = body('head', 'box', 'rigid', m, al, (a, w, h), Q=Q); T = body('tail', 'box', R, m+Q@np.array([a+L, y, z]), al, (L, W, t), Q=Q)
        tip = [(L/3, -W, -t), (L, W, t)]; S = six(H, 'head')+[dict(name='tail_push_'+v, parts=[part(T, E[i])]) for i, v in enumerate('xyz')]
        for i, v in ((1, 'side'), (2, 'up')): S.append(dict(name='wag_'+v, parts=[part(T, Q[:, i], box=tip), part(H, -Q[:, i])]))        # the tail's last third against the head
        return scene(n, kind, [H, T], S+[dict(name='tail_twist', parts=[part(T, M=cross(Q[:, 0]), box=tip)])], al, welds=[[0, 1]])
    if kind == 'press':
        c[1] = 3; g = sig(10**r.uniform(-1.4, -.6)); h = (u(.8, 1.2), u(.6, .9), u(.45, .65)); p = (u(1.3, 1.6), u(1., 1.3), u(.15, .25)); d = np.array([0, 0, h[2]+g+p[2]]); b = body('block', 'box', R, c, al, h, Q=E); lo, hi = (body(k, 'box', 'rigid', c+s*d, al, p, Q=E) for k, s in (('low', -1), ('high', 1)))
        return scene(n, kind, [b, lo, hi], [dict(name='squeeze', parts=[part(lo, E[2]), part(hi, -E[2])]), dict(name='slide', parts=[part(lo, -E[0]), part(hi, E[0])])]+six(b, 'block')+inner(b, 'block'), al, gap=g)
def cut(name, d, head, tail, at=.2):                # control: a box scene cut across its first axis into two welded pieces
    b = d['bodies'][0]; a, w, h = b['half']; Q, c = np.array(b['Q']), np.array(b['c']); H, T = (body(k, 'box', q, c+Q@np.array([m, 0, 0]), d['al'] if q != 'rigid' or b['rho'] else 0, (l, w, h), Q=Q) for k, q, m, l in (('head', head, (at-a)/2, (a+at)/2), ('tail', tail, (a+at)/2, (a-at)/2))); L = []
    V = 8*a*w*h
    for i, v in enumerate('xyz'): L.append(dict(name='push_'+v, parts=[dict(on=k['name'], f0=(E[i]/V).tolist(), A=Z, c=c.tolist()) for k in (H, T)]))
    for i, v in enumerate('xyz'): L.append(dict(name='turn_'+v, parts=[dict(on=k['name'], f0=[0.]*3, A=(np.array(cross(E[i]))/V).tolist(), c=c.tolist()) for k in (H, T)]))
    return scene(name, 'cut', [H, T], L, d['al'], welds=[[0, 1]])
def save(s):
    os.makedirs(os.path.join(HERE, 'scenes3'), exist_ok=True); json.dump(s, open(os.path.join(HERE, 'scenes3', s['name']+'.json'), 'w'), separators=(',', ':')); print(s['name'], 'density/step', s['al'], 'stiffness', [b['ratio'] for b in s['bodies']], 'gap', s.get('gap'), 'loads', len(s['loads']))
if __name__ == '__main__': [save(make(k, int(n))) for k, n in zip(sys.argv[1::2], sys.argv[2::2])]
