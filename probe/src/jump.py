"""jump.py <out> <case> <x,y or face:t> arms q=.. L=.. s=.. angles...: both sides of one crossing, LU only"""
import sys, json, numpy as np, drv, bench_cases as bc
out, cid, at, arms = sys.argv[1:5]; kw = dict(L=6, q=1., s=1e-9, tol=1e-4, ng=10); A = []
for a in sys.argv[5:]:
    if '=' in a: k, v = a.split('='); kw[k] = float(v)
    else: A += [float(v) for v in .1 + 1.37 * np.random.default_rng(12).random(12)][:int(a[1:])] if a[0] == 'n' else [float(a)]
s = kw.pop('s'); g = float(cid.split(':')[1]); R = float((cid.split(':') + ['6'])[2])
if at.startswith('face:'): t = float(at[5:]); xy = (R * np.sin(t), R + g - R * np.cos(t))
else: xy = tuple(float(v) for v in at.split(','))
for a in A:
    r = {sg: drv.one('/dev/null', cid, arms.split('/'), f"V{float(xy[0])!r},{float(xy[1])!r},{sg * s!r},{a!r}", qr=0, quiet=1, rows=2 if sg > 0 else 0, **kw) for sg in (1, -1)}
    for p, m in zip(r[1], r[-1]):
        J = [100 * (u / v - 1) for u, v in zip(p['lu'], m['lu'])]; J0 = [100 * (u / v - 1) for u, v in zip(p['lu0'], m['lu0'])]
        open(out, 'a').write(json.dumps(dict(case=cid, at=at, arm=p['arm'], ang=a, s=s, Lf=p['Lf'], **kw, J=J, J0=J0, Joff=[100 * (u / v - 1) for u, v in zip(p['lu_one'], m['lu'])], Jall=[100 * (u / v - 1) for u, v in zip(p['lu_off'], p['lu'])], Fp=p['lu'], Fm=m['lu'], ns=p['ns'], tiny=p['tiny'][:3], tinym=m['tiny'][:3], ntiny=p['ntiny'], sec=p['sec'])) + '\n'); print(cid, at, p['arm'], 'q', kw['q'], 'L', p['Lf'], 'ang %.4f' % a, 'J %', ' '.join(f'{v:+.6f}' for v in J), '| that row off', ' '.join(f'{100 * (u / v - 1):+.6f}' for u, v in zip(p['lu_one'], m['lu'])), '| all under 1e-3 off', f"{100 * (p['lu_off'][1] / p['lu'][1] - 1):+.6f}", p['ntiny'], 'piece', ['%.0e' % v for v in p['tiny'][:2]], ['%.0e' % v for v in m['tiny'][:1]], flush=True)
