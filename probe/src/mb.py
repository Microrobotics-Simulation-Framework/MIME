"""mb.py SCENE POINT dt=.. th=.. [mm=2] [fault=1] [T=..]: long steps on the fitted mesh (a new mesh each solve, at the solve's own place):
each step = a middle part over th*dt (backward solve over th*dt/2 at the half-way place, then state = 2 x solved - old) + a backward part over (1-th)*dt.
mm=2: two middle parts of th*dt/2 each (3 solves a step). ux=1: the carrying flow inside each solve is drawn on in a straight line from the last two states to the solve's own time (ux=0: the last state). th=0: the plain backward step. fault=1: the middle part is told the place and speed of its END instead of half way (planted fault)."""
import sys, json, os, time, resource, numpy as np, ref, run, scene10 as sc
def main(a):
    o = dict(v.split('=', 1) for v in a[2:]); tag = '-'.join(a[:2]+a[2:]).replace('=', ''); d = sc.load(a[0]); rho = d['rho'][a[1]]; dt = float(o.pop('dt')); th = float(o.pop('th')); fault = int(o.pop('fault', 0)); mm = int(o.pop('mm', 1)); ux = float(o.pop('ux', 0)); hl = 0.
    geo = dict(lay=.02, laywall=.05, hc=.001) if a[1] != 'HARD' else dict(lay=.01, laywall=.03, hc=.0006); geo.update({k[2:]: float(o.pop(k)) for k in list(o) if k.startswith('g_')}); d['T'] = float(o.pop('T', d['T'])); S = ref.setup(d, rho, o); assert not o, o
    os.makedirs('out', exist_ok=True); t0 = time.time(); R = []; F = 'out/%s.json' % tag; m = ref.Ref(S, dt, order=1, f=1., geo=geo); T = S['T']; P = S['pose']; n = 0
    while m.t < T-1e-9:
        ts = m.t; Es = m.E(m.a); pr = 0.; W = 0.; Fm = None
        for j in range(mm if th > 0 else 0):                   # mm middle parts of th*dt/mm each
            tj = ts+j*th*dt/mm; hj = th*dt/mm
            if fault: m.dt = hj; m.alf = 2.
            else: m.dt = hj/2
            m.usx = ux*(.5*hj/hl if hl else 0.); r = m.back_step(); m.usx = 0.; m.alf = 1.; hl = hj; fj = -np.array(r['F']); Fm = fj/mm if Fm is None else Fm+fj/mm; W += r['work']*(1. if fault else 2.); pr += r['ho']['dE'] if r['ho'] else 0.
            m.a = 2*m.a-m.ao                               # the middle part's end: twice the solved flow less the old one, riding with the mesh
            if not fault:
                q1 = np.array(P(tj+hj), float).reshape(-1, 3); m.M.X = m.M.X+m.M.glide(m.to(m.M, q1)); m.q = q1
            m.t = tj+hj
        m.usx = ux*((1-th)*dt/hl if hl else 0.); m.dt = (1-th)*dt; r = m.back_step(); m.usx = 0.; hl = (1-th)*dt; m.dt = dt; m.t = ts+dt; n += 1; W += r['work']; pr += r['ho']['dE'] if r['ho'] else 0.; Fe = -np.array(r['F']); Fm = Fe if Fm is None else Fm
        E1 = m.E(m.a); R.append(dict(t=m.t, F=Fe.tolist(), Fmid=Fm.tolist(), push=(th*Fm+(1-th)*Fe).tolist(), E=E1, dE=E1-Es, work=W, proj=pr, rise=E1-Es-pr-W, diss2=r['diss'], n=r['n']))
        if n % 5 == 0 or n < 3: json.dump(R, open(F, 'w')); print(tag, n, '%.4f' % m.t, 'F', np.round(Fe, 3).tolist(), 'rise %.2e work %.2e' % (R[-1]['rise'], W), '%.0f s' % (time.time()-t0), flush=True)
    json.dump(R, open(F, 'w')); print(tag, 'DONE steps', n, 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
