"""python sweepbox.py scene Re [fine]: n = closed room 5 x 4, start from slow flow, time .6; w = wide, c = long channel 4 high, both from rest, 5 box lengths"""
import subprocess, sys, os
sc, Re = sys.argv[1], sys.argv[2]; R = float(Re); fine = len(sys.argv) > 3; os.makedirs('out', exist_ok=True)
def go(n, **k): subprocess.run([sys.executable, 'box.py', 'out/%s_%s_%s%s.json' % (sc, Re, n, 'f' if fine else ''), 'rho=%r' % (R/1.5)]+['%s=%s' % z for z in k.items()])
if sc == 'n': base = dict(T=.6, d0=.0005, nl=90, nt=100, nyb=44, nyt=76) if fine else dict(T=.6, d0=.001, nl=60, nt=70, nyb=30, nyt=50); d = .0025 if fine else .005
else:
    d0 = .0008 if R > 99 else .003; far = dict(x0=40, room=80, H=20) if sc == 'w' else dict(x0=15, room=35, H=2)
    base = dict(T=7.5, ride=1, start='rest', d0=d0/2 if fine else d0, nl=100 if fine else 75, nt=84 if fine else 60, nyb=36 if fine else 26, nyt=90 if fine else 64, **far); d = .0125 if fine else .025
for s in (1, 0): go('s%d' % s, s=s, dt=d, **base)
for m in ((.05,) if fine else (.1, .05, .025) + ((.00625,) if sc == 'n' else ())): go('r%s' % m, rule=1, dt=m, **base)
