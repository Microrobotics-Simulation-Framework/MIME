"""gensc.py: own scenes of the third scorer: soft L, plus, T (as boxes joined AND as one body), a soft bar between two rigid boxes, small rigid bodies. python gensc.py KIND SEED ..."""
import sys, json, numpy as np
from gen3s import rotm, body, part, scene, save, cross, E, Z
def solid(name, boxes, Q, c, R, tips):               # boxes: (name, middle, half); tips: (box, weight, its part)
    lo, hi = (np.array([np.array(m, float)+v*np.array(h) for _, m, h in boxes]) for v in (-1, 1)); mid = np.round((lo.min(0)+hi.max(0))/2, 9); boxes = [(n, tuple(np.array(m, float)-mid), h) for n, m, h in boxes]      # c is the middle of the box round it
    B = [body(n, 'box', R, c+Q@np.array(m, float), 0., h, Q=Q) for n, m, h in boxes]; V = sum(8*np.prod(b['half']) for b in B); m0 = sum(8*np.prod(b['half'])*np.array(b['c']) for b in B)/V; L = []
    al = lambda f, M: [dict(on=b['name'], f0=(np.array(f, float)/V).tolist(), A=(np.array(M, float)/V).tolist(), c=m0.tolist()) for b in B]; loc = lambda M: Q@np.array(M, float)@Q.T
    for i, v in enumerate('xyz'): L.append(dict(name='push_'+v, parts=al(E[i], Z)))
    for i, v in enumerate('xyz'): L.append(dict(name='turn_'+v, parts=al([0]*3, cross(E[i]))))
    L += [dict(name='stretch', parts=al([0]*3, loc(np.diag([1, 0, -1])))), dict(name='shear', parts=al([0]*3, loc([[0, 0, 1], [0, 0, 0], [1, 0, 0]])))]
    for n, a in (('pinch', 2), ('twist', 1)): L.append(dict(name=n, parts=[part(B[k], Q[:, a]*w, box=b) for k, w, b in tips]+[part(B[0], -Q[:, a]*sum(w for _, w, _ in tips))]))
    s = scene(name, 'joined', B, L, 0., welds=[[0, k] for k in range(1, len(B))]); save(s)
    X = np.array([[np.array(m, float)-h, np.array(m, float)+h] for _, m, h in boxes]); at = {n: np.array(m, float) for n, m, _ in boxes}; b = dict(name='solid', shape='steps', ratio=R, c=np.asarray(c).tolist(), rho=0., half=abs(X).max((0, 1)).tolist(), Q=Q.tolist(), boxes=X.tolist())
    save(scene(name+'one', 'steps', [b], [dict(l, parts=[dict(l['parts'][0], on='solid')] if 'box' not in l['parts'][0] else [dict(p, on='solid', box=(np.array(p['box'])+at[p['on']]).tolist()) for p in l['parts']]) for l in s['loads']], 0.))
def make(kind, seed):
    r = np.random.default_rng([8383, seed]); u = lambda a, b: round(float(r.uniform(a, b)), 3); sig = lambda v: float('%.3g' % v); n = '%s-%d' % (kind, seed); c = np.array([u(3.7, 4.3), 3., u(2.85, 3.15)])
    if kind in ('ell', 'plus', 'tee'):
        R = sig(10**r.uniform(1.3, 3.7)); D = u(.3, .6); t, g = u(.16, .3), u(.16, .3); H = u(.55, .9)                # t: half thickness of the post, g: of the arms, D: half depth, H: half height
        if kind == 'plus': c[1] = u(2.9, 3.1); Q = rotm(r.standard_normal(3), u(.2, .8))                              # turned about any axis: no mirror plane
        else: Q = rotm((0, 1, 0), u(-.7, .7))
        if kind == 'ell': a = u(.35, .6); k = 2*a/3; B = [('post', (-a, 0, 0), (t, D, H)), ('foot', (t, 0, g-H), (a, D, g))]; T = [(1, 1., [(a-k, -D, -g), (a, D, g)])]
        else:
            a, b = u(.25, .45), u(.25, .45); z = 0. if kind == 'plus' else round(H-g, 6); e = u(-.3, .3)*(H-g) if kind == 'plus' else 0.; B = [('post', (0, 0, -z), (t, D, H)), ('right', (t+a, 0, e), (a, D, g)), ('left', (-t-b, 0, e), (b, D, g))]; T = [(1, .5, [(a/3, -D, -g), (a, D, g)]), (2, .5, [(-b, -D, -g), (-b/3, D, g)])]     # tee: the arms' top is the post's top
        return solid(n, B, Q, c, R, T)
    if kind == 'bar':
        R = sig(10**r.uniform(1.3, 3.7)); Q = rotm((0, 1, 0), u(-.6, .6)); at = lambda *m: c+Q@np.array(m, float); l, w, t = u(.35, .6), u(.25, .5), u(.1, .2); P = [(u(.25, .4), round(w+u(.05, .25), 3), u(.3, .5)) for _ in range(2)]; z = [u(-.6, .6)*(p[2]-t) for p in P]
        A = body('left', 'box', 'rigid', at(-l-P[0][0], 0, z[0]), 0., P[0], Q=Q); B = body('right', 'box', 'rigid', at(l+P[1][0], 0, z[1]), 0., P[1], Q=Q); M = body('bar', 'box', R, c, 0., (l, w, t), Q=Q)
        L = [dict(name='left_push_'+v, parts=[part(A, E[i])]) for i, v in enumerate('xyz')]+[dict(name='left_turn_'+v, parts=[part(A, M=cross(E[i]))]) for i, v in enumerate('xyz')]+[dict(name='bar_push_'+v, parts=[part(M, E[i])]) for i, v in enumerate('xyz')]
        L += [dict(name='pull', parts=[part(A, -Q[:, 0]), part(B, Q[:, 0])]), dict(name='bend', parts=[part(M, Q[:, 2]), part(A, -.5*Q[:, 2]), part(B, -.5*Q[:, 2])]), dict(name='shear', parts=[part(A, Q[:, 2]), part(B, -Q[:, 2])]), dict(name='twist', parts=[part(A, M=cross(Q[:, 0])), part(B, M=-np.array(cross(Q[:, 0])))])]
        return save(scene(n, 'joined', [A, B, M], L, 0., welds=[[0, 2], [1, 2]]))
    lo, hi = {'s': (.1, .2), 'm': (.25, .5)}[kind[-1]]; h = float('%.3g' % np.exp(r.uniform(np.log(lo), np.log(hi)))); c = [u(3.6, 4.4), u(2.7, 3.3), u(2.7, 3.3)]                 # small bodies: half a width, cells of 1: from a fifth of a cell across to a whole one
    b = dict(name='body', ratio='rigid', c=c, rho=0.); V = 4/3*np.pi*h**3
    if kind[:4] == 'ball': b.update(shape='ball', R=h)
    else: H = [h, round(h*u(.6, 1), 4), round(h*u(.6, 1), 4)]; b.update(shape='box', half=H, Q=rotm(r.standard_normal(3), u(.1, 1.2)).tolist()); V = float(8*np.prod(H))
    L = [dict(name='push_'+v, parts=[dict(on='body', f0=(E[i]/V).tolist(), A=Z, c=c)]) for i, v in enumerate('xyz')]+[dict(name='turn_'+v, parts=[dict(on='body', f0=[0.]*3, A=(np.array(cross(E[i]))/V).tolist(), c=c)]) for i, v in enumerate('xyz')]
    save(scene(n, 'small', [b], L, 0.))
if __name__ == '__main__': [make(k, int(s)) for k, s in zip(sys.argv[1::2], sys.argv[2::2])]
