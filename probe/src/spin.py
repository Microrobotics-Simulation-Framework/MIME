"""spin.py: a free disc in a round room, turned by a short push, then free.  python spin.py DENSITY_RATIO RHO MU PUSH STEP H T OUT.json [turn=.3 passes=2 x=0 rule=]"""
import sys, json, numpy as np
import march, free, ring, form as fm
def main(a):
    rb, rho, mu, p, dt, H, T = map(float, a[:7]); o = dict(z.split('=') for z in a[8:]); hard = rho >= 1000; ring.NW[0] = int(o.get('nw', 0))
    m = ring.room(2., H)[1]; march.build = lambda d, H, rho, eps=2.5e-6, dens=None, hard=False: ring.form([fm.disc(1., H, dens[0]*rho, n=int(round(64*.25/H)) if hard else None)], d['mu'], rho, eps*(H/.25), 2., H)[0]
    d = dict(room=[2*m[0], 2*m[1]], mu=mu, rho=rho, bodies=[dict(R=1.)], q0=[[m[0]+float(o.get('x', 0)), m[1], float(o.get('turn', .03))]], T=T, move=dict(kind='free', density_ratio=[rb], push_per_density=[[0, 0, p]], push_time=.5))
    r, S = free.run(d, rho, dt, H, int(o.get('passes', 2)), hard=hard, out=a[7]); r.update(args=a); r['cg'] = S.counts(); json.dump(r, open(a[7], 'w'))
main(sys.argv[1:])
