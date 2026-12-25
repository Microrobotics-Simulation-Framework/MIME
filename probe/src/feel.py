"""do slot scenes feel their slot? python feel.py SEED: fill 0.8 of the slot's width with a fixed block and compare by the scored measures (reference only)"""
import sys, json, numpy as np, gen, ref, measure as me
from iface import *
def filled(sc):
    p = np.array(sc['probe']); d = p[1]-p[0]; w = 4*np.hypot(*d); B = np.array(sc['wall']['blocks']); e = min((q[1]-q[0] for q in B), key=lambda v: np.hypot(*v)); s = json.loads(json.dumps(sc)); s['solids'].append(box(p[0], np.hypot(*e), .8*w, np.arctan2(e[1], e[0]), body=-1)); return s, w
for mv in (False, True):
    for sc in gen.scenes(int(sys.argv[1]), mv):
        if sc['group'] != 'slots' or len(sc['wall']['blocks']) != 2 or not (gen.first(sc['name']) or mv): continue
        s, w = filled(sc); t = sc['travel']*.6 if mv else 0.; P, k = points(s, t); a, b = [ref.rest(z, .5, t=t, pts=P) for z in (s, sc)]; f = me.force(a['R'], b['R']); v = me.speed(a['u'], b['u'], k, me.speeds(sc, sc['solids'])); n = 3*nbody(sc); q = rate(sc, t).ravel(); A, B = np.array(a['R']), np.array(b['R'])
        print(sc['name'], 'width %.3f' % w, 'force %.3f' % f[0], f[1], 'speed %.3f' % v['cell'], 'force of the drawn motion %.3f, end flow %.3f' % (np.hypot(*(A-B)[:2, :n]@q)/np.hypot(*B[:2, :n]@q), np.abs((A-B)[n, :n]@q)/max(abs(B[n, :n]@q), 1e-9)) if mv else '', flush=True)
