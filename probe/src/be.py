"""be.py SCENE key=value: the fitted mesh with PLAIN BACKWARD STEPS of any length: a perfect form's own time error. Every step: a new mesh at the END place, glided back to the start in small parts, the old flow
projected on it, one backward step with the mesh's true speed at the end (not way / step)."""
import sys, json, os, time, resource, numpy as np, run, rm, sc
src = open(run.__file__).read().split('def main(')[0]; n0 = src.count('w = dn/dt;'), src.count('D = s.M.glide(s.to(s.M, q1)); sk = s.M.skew(s.M.X+D)')
src = src.replace('w = dn/dt;', 'w = s.wx;').replace('D = s.M.glide(s.to(s.M, q1)); sk = s.M.skew(s.M.X+D)', 'D = s.D; sk = 1.'); assert n0 == (1, 2), n0; ns = {}; exec(compile(src, 'run_be', 'exec'), ns)
class Back(ns['March']):
    def bstep(s, parts=8):
        S, t0, t1 = s.S, s.t, s.t + s.dt; q0, V0 = s.q, None; pose = lambda t: np.array(S['pose'](t), float); roll = S['roll']; s.q, s.t = pose(t1), t1; N = s.build(); s.q, s.t = q0, t0; X1 = N.X.copy()
        def go(k):
            N.X = X1.copy(); ts = np.linspace(t1, t0, k + 1)
            for a, b in zip(ts[:-1], ts[1:]):
                qa, qb, ra, rb_ = pose(a), pose(b), roll(a), roll(b); N.X = N.X + N.glide([(N.X[v] - z[:2]) @ run.rot(y[2] - z[2] + e).T + y[:2] for v, z, y, e in zip(N.bv, qa, qb, rb_ - ra)])
                if not np.isfinite(N.skew(N.X)): return False
            return True
        for k in (parts, 4 * parts, 16 * parts):
            if go(k): break
        else: raise SystemExit('mesh turned over')
        s.build_ = s.build; s.build = lambda: N; s.rebuild(); ho = s.ho; s.build = s.build_; V = np.array(S['told'](t1), float); q1 = pose(t1); h = 1e-5; w = V[:, 2] + (roll(t1 + h) - roll(t1 - h)) / 2 / h; X0 = N.X; N.X = X1
        W = N.glide([X1[v] + V_[:2] + a * np.stack([-(X1[v] - q[:2])[:, 1], (X1[v] - q[:2])[:, 0]], 1) for v, V_, a, q in zip(N.bv, V, w, q1)]); s.wx = np.einsum('ni,eid->end', rm.NOD, N.small(W)); N.X = X0; s.D = X1 - X0; r = s.step(); r['ho'] = ho; r['stretch'] = float(N.skew(X0)); return r
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'b-' + '-'.join(a).replace('=', '')); dt = float(o.pop('dt', .05)); f = float(o.pop('f', 1)); geo = dict(lay=.02, laywall=.05); geo.update({k[2:]: float(o.pop(k)) for k in list(o) if k.startswith('g_')}); d = sc.load(a[0]); S = sc.ref(d, o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); m = Back(S, dt, order=1, f=f, geo=geo); R = []
    for i in range(round(S['T'] / dt)): r = m.bstep(); R.append(dict(t=r['t'], F=(-np.array(r['F'])).tolist(), E=r['E'], work=r['work'], diss=r['diss'], n=r['n'], stretch=r['stretch'], miss=r['ho']['miss'], dE=r['ho']['dE'])); json.dump(R, open('out/%s.json' % tag, 'w'))
    print(tag, 'steps', len(R), 'n', R[-1]['n'], 'worst stretch %.1f' % max(r['stretch'] for r in R), 'lost by the new meshes %.1e of the work' % (sum(r['dE'] for r in R) / sum(abs(r['work']) for r in R)), 'sec %.0f GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
