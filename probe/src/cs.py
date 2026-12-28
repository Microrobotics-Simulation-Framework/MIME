"""Scenes of the scorer: slow flow (density nought), bodies told, stuff carried. Everything drawn from the seed. scene(kind, seed) -> room, shapes, path of places in s in [0, 2] (s = time), special moments, starts"""
import numpy as np
KIND = ('close', 'touch', 'open', 'pass', 'spin')
rect = lambda x, y: np.array([[-x/2, -y/2], [x/2, -y/2], [x/2, y/2], [-x/2, y/2]])
turn = lambda t: np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
def scene(kind, seed, touch=1e-5):
    r = np.random.default_rng([KIND.index(kind), int(seed)]); u = lambda a, b: round(float(r.uniform(a, b)), 3); W, H = u(4.6, 5.4), u(3.6, 4.4); room = np.array([[0, 0], [W, 0], [W, H], [0, H]]); lx, ly = u(1.1, 1.7), u(.7, 1.1); x = u(1.9, W-1.9); side = float(r.choice([-1, 1])); q = lambda *a: np.array([a], float)
    if kind in ('close', 'touch'):                      # down in time 1, up in time 1
        g0, g1 = u(.2, .35), (u(.01, .03) if kind == 'close' else touch); d = u(-.25, .25) if kind == 'close' else 0.
        gap = lambda s: g1+(g0-g1)*abs(1-s); at = lambda s: q(x+d*s, ly/2+gap(s), 0); sh = [rect(lx, ly)]; c = (x+side*(lx/2+u(-.25, .15)), u(.05, .2)); info = dict(g0=g0, g1=g1)
    elif kind == 'open': g0, g1 = .002, u(.25, .4); d = u(-.3, .3); gap = lambda s: g0+(g1-g0)*s/2; at = lambda s: q(x+d*s, ly/2+gap(s), 0); sh = [rect(lx, ly)]; c = (x+side*(lx/2+u(.15, .35)), u(.05, .2)); info = dict(g0=g0, g1=g1)
    elif kind == 'pass':
        lx, ly, l2, m2 = u(.8, 1.2), u(.6, .9), u(.8, 1.2), u(.6, .9); g1 = u(.02, .04); y = u(1.4, 1.7); e = u(.8, 1.); gap = lambda s: g1; at = lambda s: np.array([[W/2-e+e*s, y, 0], [W/2+e-e*s, y+(ly+m2)/2+g1, 0]]); sh = [rect(lx, ly), rect(l2, m2)]; c = (W/2+u(-.2, .2), y+ly/2+g1/2+u(-.1, .1)); info = dict(g1=g1, e=e)
    else:                                               # spinning, its corners sweep past the floor at gap g1
        g1 = u(.02, .04); R = np.hypot(lx, ly)/2; a = u(1.4, 1.9)*side; t0 = u(-.3, .3); gap = lambda s: g1; at = lambda s: q(x, R+g1, t0+a*s/2); sh = [rect(lx, ly)]; c = (x+u(-.4, .4), u(.1, .25)); info = dict(g1=g1, turn=a, R=R)
    rad = u(.3, .5); p = [u(0, 3) for _ in range(2)]; k = [u(1, 1.8) for _ in range(2)]; c = np.array(c)
    st = dict(disc=lambda X: 1.*(np.hypot(*(X-c).T) < rad), smooth=lambda X: .5+.3*np.sin(k[0]*X[:, 0]+p[0])*np.cos(k[1]*X[:, 1]+p[1]), even=lambda X: .5+0*X[:, 0])
    return dict(room=room, sh=sh, at=at, gap=gap, start=st, blob=[*c, rad], half=kind in ('close', 'touch'), info=info, kind=kind)
def polys(sc, q): return [sc['room']]+[s@turn(p[2])+p[:2] for s, p in zip(sc['sh'], q)]
def times(sc, n):
    """n steps to s = 1 and n back; closing: even ratios of the gap (touch: the last one falls to nought); else even"""
    if sc['kind'] == 'close': i = sc['info']; g = i['g0']*(i['g1']/i['g0'])**(np.arange(n+1)/n); s = 1-(g-i['g1'])/(i['g0']-i['g1']); s[0], s[-1] = 0, 1; return np.r_[s, 2-s[-2::-1]]
    if sc['kind'] == 'touch': s = 1-np.r_[4.**-np.arange(n), 0]; return np.r_[s, 2-s[-2::-1]]
    if sc['kind'] == 'open': i = sc['info']; g = i['g0']*(i['g1']/i['g0'])**(np.arange(2*n+1)/(2*n)); s = 2*(g-i['g0'])/(i['g1']-i['g0']); s[0], s[-1] = 0, 2; return s
    return np.linspace(0, 2, 2*n+1)
def marks(sc, s_, fine=.025):
    """scoring points at time s_: even lattice of the room, and a finer one in the gap under/between, with areas and names (0 room, 1 in the gap)"""
    q = sc['at'](s_); P = polys(sc, q); W, H = sc['room'][2]; m = lambda a, b: a+(np.arange(max(int(round((b-a)/fine)), 1))+.5)*(b-a)/max(int(round((b-a)/fine)), 1); X = np.stack(np.meshgrid(m(0, W), m(0, H), indexing='ij'), 2).reshape(-1, 2); w = np.full(len(X), W*H/len(X)); box = None
    if sc['kind'] in ('close', 'touch', 'open') and sc['gap'](s_) > 0: a, b = P[1].min(0), P[1].max(0); box = [a[0], b[0], 0., a[1]]
    elif sc['kind'] == 'pass': a, b = np.maximum(P[1].min(0), P[2].min(0)), np.minimum(P[1].max(0), P[2].max(0)); box = [a[0], b[0], b[1], a[1]] if b[0]-a[0] > .05 else None
    ok = np.ones(len(X), bool); g = np.zeros(len(X), int)
    if box:
        ok = ~((X[:, 0] > box[0]) & (X[:, 0] < box[1]) & (X[:, 1] > box[2]) & (X[:, 1] < box[3])); l = lambda a, b, n: a+(np.arange(n)+.5)*(b-a)/n; n = (120, 12); Y = np.stack(np.meshgrid(l(*box[:2], n[0]), l(*box[2:], n[1]), indexing='ij'), 2).reshape(-1, 2); X = np.r_[X[ok], Y]; w = np.r_[w[ok], np.full(len(Y), (box[1]-box[0])*(box[3]-box[2])/len(Y))]; g = np.r_[g[ok], np.ones(len(Y), int)]
    return X, w, g
if __name__ == '__main__':
    for k in KIND: s = scene(k, 568651); print(k, s['room'][2], [z[2]*2 for z in s['sh']], s['at'](0).round(3).tolist(), s['info'], 'blob', s['blob'], times(s, 2).round(3), len(marks(s, 1.)[0]) if k != 'touch' else '')
