"""fall.py: a disc falling in a tall still box, 2 x 6, diameter .25, density 1.25 in 1, viscosity .1, weight 9.81 (the published case).  python fall.py STEP H T OUT.json [turn=0]. Steady push."""
import sys, json, numpy as np
import form as fo, step as st, scene10 as sc
dt, H, T = map(float, sys.argv[1:4]); o = dict(z.split('=') for z in sys.argv[5:]); A = np.pi*.125**2; d = dict(bodies=[dict(R=.125)], move=dict(density_ratio=[1.25])); end = 'done'
F = fo.Form((2., 6.), d['bodies'], 1., .1, level=H/.25, mass=sc.mass(d, 1.)); m = st.March(F, [[1., 4., float(o.get('turn', .1))]], push_mean=lambda a, b: np.array([[0, -.25*9.81*A, 0]]), free=[0], alarm=False)
try:
    for i in range(int(round(T/dt))): h = m.advance(dt); print('t %.3f v %s trials %d %.1fs' % (h['t'], h['v'].ravel(), h['trials'], h['wall']), flush=True)
except st.Stop as e: end = 'STOP '+str(e); print(end)
json.dump(dict(args=sys.argv[1:], n=F.n, end=end, t=[0]+[h['t'] for h in m.hist], V=[[0, 0, 0]]+[h['v'].ravel().tolist() for h in m.hist], q=[[1., 4., 0]]+[h['q'].ravel().tolist() for h in m.hist]), open(sys.argv[4], 'w'))
