"""own.py SCENE dt=.05,.025 [two=1]: told ways. Stores the push of the plain and the two-step rule, and the form's OWN rest resistance R (3n x 3n) at n Gauss places of every step and at its end: R q along the way"""
import sys, os, json, numpy as np, multi as m, go, film
def R(s, C):
    c = (s.rho, s.rb); M, K = s.assemble(np.array(C, float)); f = np.setdiff1d(s.on(M), s.told); f = f[K[f, f] > 0]; Y = np.zeros((s.N, len(s.told))); Y[s.told, np.arange(len(s.told))] = 1; q = m.LU(m.sp.csr_matrix(K[np.ix_(f, f)]), True)
    for i, t in enumerate(s.told): Y[f, i] = q(-K[f, t])
    q.free(); return Y.T @ K @ Y
if __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[2:]); dts = [float(v) for v in o.pop('dt', '.05').split(',')]; n = int(o.pop('n', 4)); T1 = float(o.pop('T1', 9)); os.makedirs('out', exist_ok=True)
    for dt in dts:
        s, pose, rate, T = go.scene(sys.argv[1], dict(o)); T = min(T, T1); u, w = film.places(n); A = m.march2(s, dt, T, pose, rate); s, pose, rate, T = go.scene(sys.argv[1], dict(o)); T = min(T, T1); B = m.march2(s, dt, T, pose, rate, two=True); out = []
        L = film.Law([b.R for b in s.B], s.L)
        for a, b in zip(A, B):
            t = a['t']; Rq = [R(s, pose(t - dt + v * dt)) @ rate(t - dt + v * dt).ravel() for v in u]; R1 = R(s, pose(t)); q1 = rate(t).ravel(); La = L(np.array([pose(t - dt + v * dt) for v in u])); L1 = L(pose(t))
            out.append(dict(t=t, F=a['F'].tolist(), F2=b['F'].tolist(), own=(w @ np.array(Rq) - R1 @ q1).tolist(), law=(sum(e * l @ rate(t - dt + v * dt).ravel() for e, l, v in zip(w, La, u)) - L1 @ q1).tolist(), R1q=(R1 @ q1).tolist(), L1q=(L1 @ q1).tolist(), false=a['false'], own2=b.get('own', 0.), false2=b['false'], W=a['W']))
        json.dump(out, open('out/%s-dt%g.json' % (sys.argv[1], dt), 'w')); print(sys.argv[1], dt, 'steps', len(out), 'largest own', np.abs([r['own'] for r in out]).max(), 'own less law', np.abs(np.array([r['own'] for r in out]) - np.array([r['law'] for r in out])).max(), flush=True)
