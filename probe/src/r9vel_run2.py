"""arm: python r9vel_run2.py MODE LEVELS(1/H) N SEED ; modes: poses cross box move bad"""
import resource
from r9vel_step import *
mode = sys.argv[1]; lev = [int(z) for z in sys.argv[2].split(',')]; N = int(sys.argv[3]); wh = int(sys.argv[5]) if len(sys.argv) > 5 else 0; rng = np.random.default_rng(int(sys.argv[4])); t0 = time.time(); out = []
PT = dict(REST=(0, ()), FLAGSHIP=(1381, (.05, .15, .4)), HARD=(13810, (.015, .05, .15, .4))); rest = lambda x, y: (0*x, 0*y)
u = rng.uniform(-.5, .5, (N, 2)); th = rng.uniform(0, np.pi/2, N)
def say(**k): out.append(k); print(' '.join('%s=%s' % (a, ('%.6g' % b) if isinstance(b, float) else b) for a, b in k.items()), round(time.time()-t0), flush=True)
near = [(d, t, 0.) for t in (0., .3) for d in (.1, .01, 1e-3, 1e-4)]
for pt, (al2, inner) in PT.items():
    F, Fv = force(al2)
    for m in lev:
        H = 1/m; E = []
        if mode in ('poses', 'bad', 'add', 'addf'):
            for k, (a, b, c) in enumerate([(a, b, c) for (a, b), c in zip(u, th)]+near):
                o, _ = solve(H, al2, (a*H, b*H, c), dict(bad='FADE-equal', add='ADD-th', addf='ADD-thf').get(mode, 'FADE-th'), nl=4 if mode[:3] == 'add' else 3, inner=inner, cond=m <= 8, whole=wh)
                f = o['F']; e = (f[0]-F)/F; E.append((abs(e), abs(f[0]-F)/abs(Fv), abs(f[1]/F), o.get('cond_K', 0), o.get('cond_SPD', 0), 1/o['minpivot'], o['its']))
                say(pt=pt, m=m, pose=k, err=e, rest=(f[0]-F)/Fv, side=f[1]/F, cond=o.get('cond_K', 0), condS=o.get('cond_SPD', 0), piv=o['minpivot'], its=o['its'], L2=o['L2err'], n=o['n'])
            E = np.array(E); print('SUM', mode, pt, '1/H', m, 'push worst %.2e median %.2e | rest worst %.2e median %.2e | side %.1e | cond K %.1e SPD %.1e | least pivot %.2e | rounds %d' % (E[:, 0].max(), np.median(E[:, 0]), E[:, 1].max(), np.median(E[:, 1]), E[:, 2].max(), E[:, 3].max(), E[:, 4].max(), 1/E[:, 5].max(), E[:, 6].max()), flush=True)
        if mode == 'cross':
            x = np.arange(N+1)/N; f = np.array([solve(H, al2, (z*H, .3*H, 0.), inner=inner, whole=wh)[0]['F'][0] for z in x]); d = np.abs(np.diff(f))/abs(F); d2 = np.abs(np.diff(f, 2))/abs(F); r = abs(F/Fv)
            eps = 1e-3; g = lambda e: (solve(H, al2, ((.37+e)*H, .3*H, 0.), inner=inner, whole=wh)[0]['F'][0]-solve(H, al2, ((.37-e)*H, .3*H, 0.), inner=inner, whole=wh)[0]['F'][0])/(2*e)/F
            say(pt=pt, m=m, F=(f/F-1).round(8).tolist()); print('SUM cross', pt, '1/H', m, 'of the push: spread %.2e largest step %.2e typical %.2e second difference %.2e | largest step of the rest %.2e | slope at .37: %.6e %.6e' % (np.ptp(f)/abs(F), d.max(), np.median(d), d2.max(), d.max()*r, g(eps), g(eps/4)), flush=True)
        if mode in ('box', 'tri') and al2 > 0:
            for k in range(N):
                h0 = 1/lev[0]; o, _ = solve(H, al2, (u[k, 0]*h0, u[k, 1]*h0, th[k]), inner=inner, uold=rest, body=Box if mode == 'box' else Tri); say(pt=pt, m=m, pose=k, Fx=o['F'][0], Fy=o['F'][1], piv=o['minpivot'], n=o['n'], its=o['its'])
        if mode == 'move' and al2 > 0:
            for k in range(N):
                h0 = 1/lev[0]; p0 = (u[k, 0]*h0, u[k, 1]*h0, th[k]); o1, f1 = solve(H, al2, p0, inner=inner, uold=rest); o2, _ = solve(H, al2, (p0[0]+.06, p0[1], p0[2]), inner=inner, uold=f1)
                bal = al2*(o2['kin']-o2['kin_old'])+o2['vis']-o2['F'][0]
                say(pt=pt, m=m, pose=k, F1=o1['F'][0], F2=o2['F'][0], books=bal/o2['F'][0], piv=o2['minpivot'])
json.dump(out, open('out2_%s_%s.json' % (mode, sys.argv[2].replace(',', '_')), 'w')); print('MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
