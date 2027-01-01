"""rem.py: how well the direct solves are solved. Import: wraps step.Direct so that every solve leaves |right side - A x| / |right side| (scaled, long numbers; worst column) in LOG['carry'] or LOG['core'], and Pardiso's count of changed pivots in LOG['pivots'].
python rem.py H SCENES POINT DT RULE OUT [plant]: runs scenes of fresh.json so; plant: at step 3 the carry's answer is spoilt by that much (relative), to see whether the remainder and the books tell"""
import sys, json, time, numpy as np
import step as st
LOG = dict(carry=[], core=[], pivots=[]); SPOIL = [0.]; _call = st.Direct.__call__; _init = st.Direct.__init__
def init(s, A, spd): _init(s, A, spd); s.spd = spd; LOG['pivots'].append(int(s.s.get_iparm(14)) if not spd else 0)
def call(s, b):
    x = _call(s, b); D = s.d if b.ndim == 1 else s.d[:, None]
    if SPOIL[0] and not s.spd: x = x+SPOIL[0]*np.sqrt((x**2).mean())*np.random.default_rng(1).normal(size=x.shape)
    g = D*b; r = np.atleast_2d((g-s.full@(x/D)).astype(float).T); q = np.linalg.norm(np.atleast_2d(g.T), axis=1); k = q > 0; LOG['core' if s.spd else 'carry'].append(float((np.linalg.norm(r, axis=1)[k]/q[k]).max()) if k.any() else 0.); return x
st.Direct.__init__ = init; st.Direct.__call__ = call
def take(): o = {k: (max(v) if v else 0) for k, v in LOG.items()}; [v.clear() for v in LOG.values()]; return o
if __name__ == '__main__':
    import march as mc
    H, names, pts, dt, rule, out = float(sys.argv[1]), sys.argv[2].split(','), sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6]; pl = float(sys.argv[7]) if len(sys.argv) > 7 else 0.; R = {}; S0 = json.load(open('fresh.json')); step0 = st.Sim.step
    for n in names:
        L = []; k = [0]
        def step(s, *a, **w): k[0] += 1; SPOIL[0] = pl if k[0] == 3 else 0.; F, o = step0(s, *a, **w); t = take(); t['shut'] = float(o.get('shut', 0)); t['lost'] = float(s.F.lost); L.append(t); return F, o
        st.Sim.step = step; d = S0[n]; t0 = time.time()
        try: mc.told(d, d['rho'][pts], dt, H, rule, hard=pts == 'HARD')
        except (SystemExit, Exception) as e: print('ENDED', repr(e)[:200])
        R['%s %s %g %g %s' % (n, pts, H, dt, rule)] = L; json.dump(R, open(out, 'w')); print('REM', n, pts, H, dt, rule, 'steps', len(L), {q: '%.1e' % max(abs(z[q]) for z in L) for q in L[0]}, 'step 3:' if pl else '', {q: '%.1e' % L[2][q] for q in L[2]} if pl else '', '%.0f s' % (time.time()-t0), flush=True)
