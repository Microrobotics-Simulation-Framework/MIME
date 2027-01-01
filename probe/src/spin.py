"""spin.py: a free disc in a round room, turned by a short push, then free.  python spin.py DENSITY_RATIO RHO MU PUSH STEP H T OUT.json [turn=.3 passes=2 x=0]"""
import sys, json, time, numpy as np
import form as fo, step as st, scene10 as sc, ring
def main(a):
    rb, rho, mu, p, dt, H, T = map(float, a[:7]); o = dict(z.split('=') for z in a[8:]); ring.NW[0] = int(o.get('nw', 0)); n, c = ring.middle(2., H); k = dict(n=64) if rho >= 1000 else {}
    d = dict(bodies=[dict(R=1.)], rho=rho, q0=[[c+float(o.get('x', 0)), c, float(o.get('turn', .03))]], move=dict(kind='free', density_ratio=[rb], push_per_density=[[0, 0, p]], push_time=.5))
    F = fo.Form((2*c, 2*c), d['bodies'], rho, mu, level=H/.25, mass=sc.mass(d, rho), ring=2., **k); m = st.March(F, d['q0'], push_mean=sc.push_mean(d, rho), free=[0], passes=int(o.get('passes', 2)), alarm=bool(int(o.get('alarm', 1)))); end = 'done'; print('amounts', F.n, flush=True)
    try:
        for i in range(int(round(T/dt))): h = m.advance(dt); print('t %.4f v %s gap %.4g E %.6g books %.0e %.0e alarm %.0e trials %d %.1fs' % (h['t'], h['v'].ravel(), h['gap'], h['energy'], h['book1'], h['book2'], h.get('alarm', 0), h['trials'], h['wall']), flush=True)
    except st.Stop as e: end = 'STOP '+str(e); print(end)
    json.dump(dict(args=a, n=F.n, end=end, t=[0]+[h['t'] for h in m.hist], V=[[0, 0, 0]]+[h['v'].ravel().tolist() for h in m.hist], q=[h['q'].ravel().tolist() for h in m.hist], E=[h['energy'] for h in m.hist], alarm=[h.get('alarm', 0) for h in m.hist]), open(a[7], 'w'))
main(sys.argv[1:])
