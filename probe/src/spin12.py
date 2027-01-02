"""spin12.py: a free disc in a round room, turned by a short push, then free, by the step of rad.py.  python spin12.py DENSITY_RATIO RHO MU PUSH STEP H T OUT.json"""
import sys, json, time, types, numpy as np
import ring, form as fm, free12, rad
def main(a):
    rb, rho, mu, p, dt, H, T = map(float, a[:7]); m = ring.room(2., H)[1]; d = dict(room=[2*m[0], 2*m[1]], mu=mu, rho=rho, bodies=[dict(R=1.)], q0=[[m[0], m[1], .03]], T=T, move=dict(kind='free', density_ratio=[rb], push_per_density=[[0, 0, p]], push_time=.5)); r = dict(args=a, t=[0.], V=[[0., 0, 0]], n=0, trials=[], shut=[], rise=[], log=[], who='rad'); E = [0.]
    free12.fm = types.SimpleNamespace(Form=lambda B, mu, rho, eps: ring.form(B, mu, rho, eps, 2., H)[0])
    def row(t, h, e, f, q, v, b, gap=9., trials=1): r['t'].append(float(t)); r['V'].append(np.asarray(v, float).ravel().tolist()); r['trials'].append(trials); r['shut'].append(float(b['shut'])); r['rise'].append(float(b['own'])/max(b['turn'], 1e-300)); print('t %.4f v %s trials %d shut %.0e rise %.1e' % (t, np.round(r['V'][-1], 5), trials, b['shut'], r['rise'][-1]), flush=True)
    w = time.time(); free12.run(d, rho, dt, np.array(d['q0']), [fm.disc(1., H, rb*rho, n=int(round(64*.25/H)) if rho >= 1000 else None)], {}, 'rad', 2, row, lambda t: None, lambda z: (print(z, flush=True), r['log'].append(z))); r['sec'] = time.time()-w; r['halved'] = [z for z in r['log'] if 'HALVED' in z]; json.dump(r, open(a[7], 'w'))
main(sys.argv[1:])
