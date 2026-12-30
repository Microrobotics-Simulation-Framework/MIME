"""joins runs of one scene on several grids into ref/<scene>.npz with its own error. python mkref.py REFDIR SCENE RUN_fine RUN_mid [RUN_coarse] [order]
order 0: the finest run is the value; 1: the grids' errors fall in step with the cell (ratio 1.5): 3 fine - 2 mid. Own error = largest distance of the value of record to the finest run and, for three runs, to the same joining of the coarser pair (rms over time / rms of the force)."""
import sys, json, numpy as np
def load(f):
    z = np.load(f); a = json.loads(str(z['args']))
    if 'rows' in z: r = z['rows']; return a, dict(t=r[:, 0], F=r[:, 1:4], T=r[:, 4:7], J=r[:, 7:10], JT=r[:, 10:13], c=r[:, 13:16], Q=r[:, 16:25], V=r[:, 25:28], w=r[:, 28:31], K=r[:, 31])
    e = np.array([0, 0, 1.]); v = lambda q: z[q][:, None]*e; o = 0*v('F'); return a, dict(t=z['t'], F=v('F'), T=o, J=v('J'), JT=o, c=v('z'), V=v('V'), w=o, K=z['K'])
if __name__ == '__main__':
    A = sys.argv[3:]; order = int(A.pop()) if A[-1] in '012' else 0; R = [load(f) for f in A]; t = R[0][1]['t']
    for _, r in R[1:]: t = t[[np.abs(r['t']-x).min() < 1e-7 for x in t]]
    P = [{k: v[[np.abs(r['t']-x).argmin() for x in t]] for k, v in r.items()} for _, r in R]; q = {0: 0., 1: 2., 2: .8}[order]; rec = {k: v+q*(v-P[1][k]) if k not in 'tQ' else v for k, v in P[0].items()}
    m = t > .049; rms = lambda x: np.sqrt((x[m]**2).sum(1).mean()); err = {}
    alt = [P[0]]+([{k: P[1][k]+q*(P[1][k]-P[2][k]) for k in P[0] if k not in 'tQ'}] if len(P) > 2 else [])
    if order == 0: alt = [P[1]]
    for k in ('F', 'T', 'V', 'w', 'J'): s = rms(rec[k]); err[k] = max(rms(x[k]-rec[k]) for x in alt)/s if s > 1e-9 else 0.
    err['Fmax'] = max((np.abs(x['F']-rec['F']).max(1)/np.sqrt((rec['F']**2).sum(1)+1e-300))[m].max() for x in alt) if rms(rec['F']) > 1e-9 else 0.
    ft = lambda x: np.c_[x['F'], x['T']/1.41]; s = rms(ft(rec)); err['force'] = max(rms(ft(x)-ft(rec)) for x in alt)/s; nm = np.sqrt((ft(rec)**2).sum(1)); err['force_worst'] = max((np.sqrt(((ft(x)-ft(rec))**2).sum(1))/np.maximum(nm, s))[m].max() for x in alt)
    g = [np.abs(t-i*.05).argmin() for i in range(1, int(round(t[-1]/.05))+1)]                       # false jump: means over steps of .05, steps 1 to 3 left out, as the scorer does
    st = lambda x: np.diff(np.r_[np.zeros((1, 6)), np.c_[x['J'], x['JT']/1.41][g]], axis=0)/.05; err['jump'] = max((np.sqrt((np.diff(st(x)-st(rec), axis=0)**2).sum(1))/np.maximum(s, np.sqrt((st(rec)[1:]**2).sum(1))))[2:].max() for x in alt) if t[-1] < 1.7 else 0.
    np.savez(sys.argv[1]+'/'+sys.argv[2]+'.npz', scene=sys.argv[2], args=json.dumps(R[0][0]), order=order, **rec, **{'err_'+k: v for k, v in err.items()}); print('%-22s order %d n %d' % (sys.argv[2], order, len(P)), ' '.join('%s %.2f%%' % (k, 100*v) for k, v in err.items() if k in ('force', 'force_worst', 'jump', 'V', 'w', 'J') and v > 0))
