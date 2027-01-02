"""scene.py: a scene file -> one description. Each of a body's three motions (x, y, turn) is either told (the push is the answer) or left free under an outer push (the motion is the answer), for rigid and storing matter alike. Water and bodies at rest at t = 0."""
import json, numpy as np, outline as ol
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return z*z*(3-2*z)                         # a smooth start to speed 1
def way(t, tr=.25): z = min(max(t/tr, 0.), 1.); return tr*(z**3-z**4/2) if t < tr else tr/2+t-tr
class Scene:
    """room, rho, mu, T; bodies; q0 (n, 3); told (n, 3) true or false; pose(t), rate(t) of the told motions, after(t) the rate just after t, jumps: their times; push(t0, t1) the outer push's mean (n, 3); mass (n, 3); carried(t, Y): push per area at the matter's rest places Y (None: none)"""
    def __init__(s, file, name, point):
        J = json.load(open(file)); s.name, s.point = name, point; s.jumps = []; s.carried = None
        if 'scenes' in J: s.storing(J, J['scenes'][name])
        else: s.rigid(J[name], point)
    def rigid(s, d, point):
        s.room, s.bodies, s.T, s.mu, s.rho = d['room'], d['bodies'], d['T'], d['mu'], float(dict(d['rho'], REST=0.)[point]); s.q0 = np.array(d['q0'], float); n = len(s.bodies); m = d['move']; free = m['kind'] == 'free'; s.told = np.full((n, 3), not free); s.mass = np.zeros((n, 3)); s.pose = lambda t: s.q0; s.rate = s.after = lambda t: 0*s.q0; s.push = lambda a, b: 0*s.q0; s.points = d.get('points')
        if free:
            p, T = np.array(m['push_per_density'], float)*s.rho, m['push_time']; I = lambda t: (lambda z: T*(3*z*z-2*z**3))(min(max(t/T, 0.), 1.)); s.push = lambda a, b: p*(I(b)-I(a))/(b-a)
            for i, (b, r) in enumerate(zip(s.bodies, m['density_ratio'])): A, c, K = ol.moments(ol.shape(b)); s.mass[i] = r*s.rho*np.array([A, A, K])
            return
        V = np.array(m['V'], float); j = d.get('jump')
        if not j: s.pose = lambda t: s.q0+way(t)*V; s.rate = s.after = lambda t: ramp(t)*V; return
        tj = j['t']; s.jumps = [tj]; stop = j['kind'] == 'stop'; w = lambda t, on: ((0. if on else ramp(t)) if stop else float(on))      # stop: speed 1, nought after tj; go: at rest until tj, speed 1 after it
        s.pose = (lambda t: s.q0+way(min(t, tj))*V) if stop else (lambda t: s.q0+max(t-tj, 0.)*V); s.rate = lambda t: w(t, t > tj+1e-9)*V; s.after = lambda t: w(t, t > tj-1e-9)*V
    def storing(s, J, d):
        s.room, s.T, s.mu, s.rho = J['common']['room'], d['T'], 1., float(d['density']); r = d['rest']; s.bodies = [dict({'box': [r['w'], r['h']]} if r['kind'] == 'box' else {'R': r['R']} if r['kind'] == 'disc' else r['outline'], G=float(d['G']), rho=s.rho, stretch=d.get('stretch_at_start', [[1, 0], [0, 1]]))]; s.q0 = np.array([[*d['middle'], d.get('turned', 0.)]], float); s.mass = np.zeros((1, 3)); s.points = d.get('points')
        word = [d.get('drive', {}).get(k, 'free').split() for k in ('x', 'y', 'turn')]; num = lambda w: float(w.replace('*r(t)', '').replace('r(t)', '1')); s.told = np.array([[w[0] == 'told' for w in word]]); V, f = (np.array([[num(w[1]) if w[0] == k else 0. for w in word]]) for k in ('told', 'given'))
        s.pose = lambda t: s.q0+way(t)*V; s.rate = s.after = lambda t: ramp(t)*V; s.push = lambda a, b: f*(way(b)-way(a))/(b-a)
        if 'push_per_area' in d: amp = float(d['push_per_area'].split('*')[0]); s.carried = lambda t, Y: amp*(np.sin(np.pi*t/.6)**2 if t < .6 else 0.)*(np.array([1, .3])+Y@np.array([[0, .5], [.5, 0]]))
