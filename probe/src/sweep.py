"""python sweep.py d Re : full, term out, and the step rule at moves of 1/15, 1/30, 1/60, 1/240 of the diameter; travel 5 diameters; then settled values"""
import subprocess, sys, os
d, Re = sys.argv[1], sys.argv[2]; R = float(Re); os.makedirs('out', exist_ok=True)
def go(n, **k): subprocess.run([sys.executable, 'ball.py', 'out/%s_%s_%s.json' % (d, Re, n), 'd='+d, 'Re='+Re]+['%s=%s' % z for z in k.items()])
dt = .00333333333333 if R > 99 else .01666666666666
base = dict(T=10, nr=280, nk=48 if R < 99 else 72, L=3.8)
for s in (1, 0): go('s%d' % s, s=s, dt=dt, **base)
for m in (15, 30, 60, 240): go('r%d' % m, rule=1, dt=2/m, **base)
go('s1f', s=1, dt=dt/2, **{**base, 'nr': 400, 'nk': 96}); go('s0f', s=0, dt=dt/2, **{**base, 'nr': 400, 'nk': 96}); go('r15f', rule=1, dt=2/15, **{**base, 'nr': 400, 'nk': 96})
if R < 101:
    T, h, L = (6000, .5, 8) if R < 1 else (400, .05, 6) if R < 9 else (100, .02, 5)
    for s in (1, 0): go('S%d' % s, s=s, dt=h, T=T, L=L, nr=260, nk=48 if R < 99 else 72)
