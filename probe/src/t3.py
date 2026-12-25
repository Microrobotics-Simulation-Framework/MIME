"""t3.py OUT off=.. dmax=.. steps=.. noise=..: long runs of the 1-D model, the wall swinging over six cells; every form on its own path, against the exact read (cut by both, n 24)"""
import numpy as np, toy as Y, sys, json
o = dict(off=.37, dmax=.2, steps=600, noise=1e-6, n=4, dt=.05, g=.1, h=1.)
for a in sys.argv[2:]: k, v = a.split('='); o[k] = float(v)
o['n'] = int(o['n']); Y.H = o['h']; Y.NC = int(round(16 / o['h']))
dt = o['dt']; A = 3.; P = 2 * np.pi * A * dt / o['dmax']; pos = lambda t: 6 + o['off'] + A * np.sin(2 * np.pi * t / P); out = {}
for V in (1., 0.):
    runs = {'ref': ('A', 24, 0.), 'refG': ('A', 24, o['g']), 'F1': ('F1', o['n'], 0.), 'F1c': ('F1c', o['n'], 0.), 'A': ('A', o['n'], 0.), 'F2c': ('F2c', o['n'], 0.), 'Bc': ('Bc', o['n'], 0.), 'K': ('K', o['n'], 0.), 'O': ('Oc', o['n'], 0.), 'G': ('G', o['n'], o['g']), 'Gc': ('Gc', o['n'], o['g'])}
    S = {k: Y.start(pos(0.), V, float, 12, g) for k, (f, n, g) in runs.items()}; R = {k: dict(F=[], E=[], mc=[], um=[]) for k in runs}; births = 0
    for i in range(int(o['steps'])):
        a2 = pos((i + 1) * dt); births += int(Y.j0(a2) < Y.j0(S['ref'].a))
        for k, (f, n, g) in runs.items():
            um = float(np.abs(Y.sample(S[k], 60)).max()); S[k], r = Y.step(S[k], a2, V, dt, f, n, float, g, noise=o['noise'] * (-1) ** i); R[k]['F'].append(float(r['F'])); R[k]['E'].append(float(r['E'])); R[k]['mc'].append(r['mc']); R[k]['um'].append(um)
    res = dict(births=births)
    for k in runs:
        if k[:3] == 'ref': continue
        ref = R['refG' if k[0] == 'G' else 'ref']; F, Fr = np.array(R[k]['F']), np.array(ref['F']); E, Er = np.array(R[k]['E']), np.array(ref['E']); sc = np.abs(Fr).mean(); e = np.abs(F - Fr) / sc; um = np.maximum(np.array(R[k]['um']), 1e-3 * max(R[k]['um']))
        res[k] = dict(size=float((np.array(R[k]['mc']) / um).max()), over10=int((np.array(R[k]['mc']) / um > 10).sum()), fmax=float(e.max()), fover=int((e > 1e-3).sum()), fmed=float(np.median(e)), rises=int((np.diff(E) > 1e-9 * E[:-1]).sum()) if V == 0 else -1, rise_ref=int((np.diff(Er) > 1e-9 * Er[:-1]).sum()) if V == 0 else -1, Eend=float(E[-1] / Er[-1] - 1), dstep=float(np.abs(np.diff(F - Fr, 2)).max() / sc))
    res['G_vs_plain'] = float(np.abs(np.array(R['refG']['F']) - np.array(R['ref']['F'])).max() / np.abs(R['ref']['F']).mean()); out['V%g' % V] = res
json.dump(dict(o=o, res=out), open(sys.argv[1], 'w'))
for V, r in out.items():
    print(V, 'births', r['births'], 'jump term changes the force by', '%.1e' % r['G_vs_plain'])
    for k, v in r.items():
        if isinstance(v, dict): print('  %-4s size %.1e (steps over 10: %d)  force err max %.1e med %.1e over 1e-3: %d  rises %d  E end %+.1e' % (k, v['size'], v['over10'], v['fmax'], v['fmed'], v['fover'], v['rises'], v['Eend']))
