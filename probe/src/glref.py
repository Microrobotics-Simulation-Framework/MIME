"""glref.py SCENE.json POINT dt=.0125 f=1 T=.7 save=.4: true motion of a told body along any straight way (ale9's program; only the stretching of the mesh is new: along x and along y). -> out/NAME-POINT-dt-f.npz (t, F, E ...), and the flow at t = save as a field"""
import sys, os, json, numpy as np, scene9, scene8, ale9
from fem8 import mono
def march_of(f, point):
    d = json.load(open(f)); q0, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp
    return dict(name=d['name'], room=tuple(d['room']), rho=scene9.POINT[point], point=point, T=float(d.get('T', 1.)), V=V, bodies=[dict(kind='told', rest=np.array(d['rest']))], pose=lambda t: q0+ra(t)[0]*V, rate=lambda t: ra(t)[1]*V)
class Flow(ale9.Flow):
    def tab(s, i, x): c = s.qm[i]; return np.interp(x, [0, c-1.5, c+1.5, s.room[i]], [0, 1, 1, 0])
    def vert(s, q):
        p = s.p0.copy()
        for i in (0, 1): p[:, i] += (q[i]-s.qm[i])*s.tab(i, s.p0[:, i])
        return np.r_[p, p[s.e].mean(1)]
    def wind(s, q, z): w = np.stack([z[i]*s.tab(i, s.p0[:, i]) for i in (0, 1)], 1); return np.r_[w, w[s.e].mean(1)]
    def step(s, t, *a):
        r = super().step(t, *a); s.now = (t, r[0], r[5])
        if s.save and abs(t-s.save) < 1e-9:
            u, V = r[0], r[5]; C = np.linalg.inv(mono(ale9.K, ale9.lat(ale9.K))[0]); m = mono(ale9.K, np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5]]))[0]@C; n = len(s.T); np.savez_compressed(s.to, V=V, T=s.T.astype(np.int32), G=np.arange(6*n).reshape(-1, 6).astype(np.int32), u=np.stack([(u[s.G+d*s.N]@m.T).ravel() for d in (0, 1)], 1).astype(np.float32))
        return r
if __name__ == '__main__':
    f, point = sys.argv[1:3]; o = dict(v.split('=') for v in sys.argv[3:]); dt, q, T = float(o.get('dt', .0125)), float(o.get('f', 1)), float(o.get('T', .7)); os.makedirs('out', exist_ok=True); scene9.march = march_of; n = 'out/%s-%s-%g-%g-%d' % (os.path.basename(f)[:-5], point, dt, q, int(o.get('order', 2)))
    Flow.save = float(o.get('save', 0)); Flow.to = 'out/%s-%s-start.npz' % (os.path.basename(f)[:-5], point); Flow(f, point, dt, q, .3, int(o.get('order', 2))).run(T, float(o.get('fault', 0)), n)
