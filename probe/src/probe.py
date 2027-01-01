"""probe.py: after a march, all bodies moved in small ways over the same old flow: jumps, the grid's mark, the own slope.
python probe.py SCENES.json NAME POINT STEP OUT.json march=STEPS [level= two= passes= places=41 span=.25 plant=0]"""
import sys, os, json, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st, run as rn
def main(a):
    f, name, pt, dt, out = a[:5]; o = dict(z.split('=') for z in a[5:]); dt = float(dt); lev = float(o.get('level', 1)); d = sc.load(name, f); rho = dict(d['rho'], REST=0.)[pt]; fkw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; plant = float(o.get('plant', 0))
    if 'law' in fkw or 'wall' in fkw: fkw.setdefault('lay', dt)
    fkw.setdefault('n', rn.ly.LAW['n'] if fkw.get('law') else 64 if pt == 'HARD' else 32)
    F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=lev, **fkw); m = st.March(F, d['q0'], sc.pose(d), sc.rate(d), passes=int(o.get("passes", 2)), two=bool(int(o.get('two', 0))), end=bool(int(o.get('end', 0))), alarm=False); n = int(o['march'])
    for i in range(n): h = m.advance(dt)
    nb = len(d['bodies']); way = np.random.default_rng(3).normal(size=(nb, 3)); way /= abs(way).max(); mv = np.array([np.any(z) for z in d['move']['V']]); way[~mv] *= .3; P, t1 = sc.pose(d), m.t+dt; V = sc.rate(d); path = int(o.get('path', 1)); keep = dict(m.__dict__); f0 = h['force']; res = {}
    # path=1: the bodies reach the moved places within the step (grids and flow go along); 0: the grids are put there at once, the old flow with them
    def force(e, two=False):
        """the force at the end of the next step (two: and of the one after) when every body lies e x way off its told place"""
        if (e, two) in res: return res[e, two]
        m.__dict__.update(keep); m.pose = (lambda t: P(t)+e*way*min(1., (t-keep['t'])/dt)) if path else (lambda t: P(t)+e*way); m.rate = (lambda t: V(t)+(e*way/dt if t < t1-1e-9 else 0.)) if path else V; h1 = m.step(dt, m.pose(t1), m.rate(t1)) if not two else None
        if two: m.hist = []; m.advance(dt); g = m.advance(dt)['force']
        else: g = h1['force']*(1+plant*(e > .1003))
        res[e, two] = g; return g
    size = np.array([max(np.hypot(*f0[3*b:3*b+2]), 1e-9) for b in range(nb)]).max(); cut = lambda g: np.array([g[3*b+k] for b in range(nb) for k in (0, 1)])/size*100
    N, L = int(o.get('places', 41)), float(o.get('span', .25))*lev; x = np.linspace(0, L, N); R = dict(scene=name, point=pt, step=dt, options=o, H=F.H, size=float(size), amounts=F.n)
    Y = np.array([cut(force(z)) for z in x]); t = 2*x/L-1; c = np.polynomial.chebyshev; off = Y-c.chebval(t, c.chebfit(t, Y, 9)).T; R['places'] = x.tolist(); R['Y'] = Y.tolist(); R['mark_pct'] = abs(off).max(0).tolist(); R['swing_pct'] = np.ptp(Y, 0).tolist()
    # a jump anywhere in the span: what the values rise from place to place less what the slopes at both ends say; then halve where that is worst
    S = np.array([(cut(force(z+1e-6))-cut(force(z)))/1e-6 for z in x]); miss = np.diff(Y, axis=0)-np.diff(x)[:, None]*(S[1:]+S[:-1])/2; R['unexplained_pct'] = float(abs(miss).max()); i = int(np.argmax(abs(miss).max(1))); lo, mi, hi = x[i], (x[i]+x[i+1])/2, x[i+1]; ylo, ymi, yhi = Y[i], cut(force(mi)), Y[i+1]; J = []
    while hi-lo > 1e-6*F.H:                                                 # halve towards the larger step
        l, r = (cut(force((lo+mi)/2)), cut(force((mi+hi)/2))); pts = [(lo, ylo), ((lo+mi)/2, l), (mi, ymi), ((mi+hi)/2, r), (hi, yhi)]; k = int(np.argmax([abs(pts[j+2][1]-2*pts[j+1][1]+pts[j][1]).max() for j in range(3)])); (lo, ylo), (mi, ymi), (hi, yhi) = pts[k:k+3]; J.append([hi-lo, float(abs(yhi-ylo).max())])
    R['bisect'] = J; R['jump_pct'] = J[-1][1]
    json.dump(R, open(out, 'w'), indent=0); x2 = np.linspace(0, L, int(o.get('next', 7))); Y2 = np.array([cut(force(z, True)) for z in x2]); R['Y2'] = Y2.tolist(); t = 2*x2/L-1; R['mark_next_step_pct'] = abs(Y2-c.chebval(t, c.chebfit(t, Y2, 4)).T).max(0).tolist(); R['swing_next_step_pct'] = np.ptp(Y2, 0).tolist()
    G = []
    for z in (np.linspace(.1, .9, 5)*L if int(o.get('slope', 1)) else []): s = {h: (cut(force(z+h))-cut(force(z-h)))/(2*h) for h in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}; best = (4*s[1e-4]-(s[1e-4]*0+(cut(force(z+2e-4))-cut(force(z-2e-4)))/4e-4))/3; G.append({('%g' % h): float(abs(v-best).max()/max(abs(best).max(), 1e-300)*100) for h, v in s.items()})
    R['slope_off_pct'] = G; json.dump(R, open(out, 'w'), indent=0); print(name, pt, o, 'mark', np.round(R['mark_pct'], 4), 'swing', np.round(R['swing_pct'], 3), 'jump', R['jump_pct'], 'unexplained', R['unexplained_pct'])
if __name__ == '__main__': main(sys.argv[1:])
