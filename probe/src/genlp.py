"""genlp.py: soft L and plus in 3-D, as boxes joined into one solid. python genlp.py -> scenes3/ell3.json, plus3.json"""
import json, numpy as np
from gen3s import rotm, body, part, scene, save, cross, E, Z
def make(name, boxes, th, R, tips):
    Q = rotm((0, 1, 0), th); c = np.array([4.15, 3., 3.05]); B = [body(n, 'box', R, c+Q@np.array(m, float), 0., h, Q=Q) for n, m, h in boxes]; V = sum(8*np.prod(b['half']) for b in B); m0 = sum(8*np.prod(b['half'])*np.array(b['c']) for b in B)/V; L = []
    al = lambda f, M: [dict(on=b['name'], f0=(np.array(f, float)/V).tolist(), A=(np.array(M, float)/V).tolist(), c=m0.tolist()) for b in B]; loc = lambda M: Q@np.array(M, float)@Q.T
    for i, v in enumerate('xyz'): L.append(dict(name='push_'+v, parts=al(E[i], Z)))
    for i, v in enumerate('xyz'): L.append(dict(name='turn_'+v, parts=al([0]*3, cross(E[i]))))
    L += [dict(name='stretch', parts=al([0]*3, loc(np.diag([1, 0, -1])))), dict(name='shear', parts=al([0]*3, loc([[0, 0, 1], [0, 0, 0], [1, 0, 0]])))]
    for n, a in (('pinch', 2), ('twist', 1)): L.append(dict(name=n, parts=[part(B[k], Q[:, a]*w, box=b) for k, w, b in tips]+[part(B[0], -Q[:, a]*sum(w for _, w, _ in tips))]))
    s = scene(name, 'joined', B, L, 0., welds=[[0, k] for k in range(1, len(B))]); one(s, boxes, Q, c, R); return s
def one(s, boxes, Q, c, R):                          # the same solid as ONE body, the same loads
    X = np.array([[np.array(m, float)-h, np.array(m, float)+h] for _, m, h in boxes]); at = dict((n, np.array(m, float)) for n, m, _ in boxes); b = dict(name='solid', shape='steps', ratio=R, c=c.tolist(), rho=0., half=abs(X).max((0, 1)).tolist(), Q=Q.tolist(), boxes=X.tolist()); L = []
    for l in s['loads']:
        if 'box' not in l['parts'][0]: P = [dict(l['parts'][0], on='solid')]
        else: P = [dict(p, on='solid', box=(np.array(p['box'])+at[p['on']]).tolist()) for p in l['parts']]
        L.append(dict(l, parts=P))
    save(scene(s['name']+'one', 'steps', [b], L, 0.))
D = .4; t = .55/3
save(make('ell3', [('post', (-.55, 0, 0), (.25, D, .6)), ('foot', (.25, 0, -.4), (.55, D, .2))], .3, 100., [(1, 1., [(.55-2*t, -D, -.2), (.55, D, .2)])]))
save(make('plus3', [('post', (0, 0, 0), (.2, D, .8)), ('right', (.5, 0, 0), (.3, D, .2)), ('left', (-.5, 0, 0), (.3, D, .2))], .4, 100., [(1, .5, [(.1, -D, -.2), (.3, D, .2)]), (2, .5, [(-.3, -D, -.2), (-.1, D, .2)])]))
def bridge(th=.3, R=100.):                         # a soft bar between two rigid boxes: a body joined under two stiffer ones
    Q = rotm((0, 1, 0), th); c = np.array([4.1, 3., 3.05]); at = lambda *m: c+Q@np.array(m, float); A = body('left', 'box', 'rigid', at(-.75, 0, 0), 0., (.3, .5, .4), Q=Q); B = body('right', 'box', 'rigid', at(.75, 0, .1), 0., (.3, .5, .4), Q=Q); M = body('bar', 'box', R, c, 0., (.45, .35, .15), Q=Q)
    L = [dict(name='left_push_'+v, parts=[part(A, E[i])]) for i, v in enumerate('xyz')]+[dict(name='left_turn_'+v, parts=[part(A, M=cross(E[i]))]) for i, v in enumerate('xyz')]+[dict(name='bar_push_'+v, parts=[part(M, E[i])]) for i, v in enumerate('xyz')]
    L += [dict(name='pull', parts=[part(A, -Q[:, 0]), part(B, Q[:, 0])]), dict(name='bend', parts=[part(M, Q[:, 2]), part(A, -.5*Q[:, 2]), part(B, -.5*Q[:, 2])]), dict(name='shear', parts=[part(A, Q[:, 2]), part(B, -Q[:, 2])]), dict(name='twist', parts=[part(A, M=cross(Q[:, 0])), part(B, M=-np.array(cross(Q[:, 0])))])]
    save(scene('bridge', 'joined', [A, B, M], L, 0., welds=[[0, 2], [1, 2]]))
bridge()
