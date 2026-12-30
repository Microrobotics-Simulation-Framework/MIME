"""python pool.py N job job ..: job = scene:density:level, up to N at once. Levels a coarse step, b half step, c half step and finer mesh; d quarter step; m1 m2 m3 method 2 at steps .01 .005 .0025 (m0 .02); n1 = m1 on a finer mesh"""
import sys, os, subprocess, time
os.makedirs('out', exist_ok=True); J = sys.argv[2:]; N = int(sys.argv[1]); run = []; t0 = time.time(); bad = 0
def cmd(j):
    s, r, l = j.split(':'); R = float(r); lay = .015 if R >= 500 else .03 if R >= 50 else .06 if R >= 5 else .1; o = 'out/%s_%s_%s.json' % (s, r, l); e = ['scene='+s, 'rho='+r]
    if l[0] == 'n': dt = .01/2**(int(l[1])-1); return [sys.executable, 'char.py', o, *e, 'dt=%g' % dt, 'h=.28', 'p=4', 'eps=.005', 'lay=%g' % (lay*.9/(dt/R)**.5)]
    if l[0] == 'm': k = int(l[1]); dt = .01/2**(k-1); return [sys.executable, 'char.py', o, *e, 'dt=%g' % dt, 'h=.4', 'p=4', 'eps=.01', 'lay=%g' % (lay*1.5/(dt/R)**.5)]
    if l == 'z': return [sys.executable, 'ale.py', o, *e, 'dt=.02', 'q=1.3225', 't1=2e-4', 'lay=%g' % (lay*1.5), 'h=.45', 'eps=.02']
    fine = l == 'c'; k = dict(a=0, b=1, c=1, d=2)[l]; return [sys.executable, 'ale.py', o, *e, 'dt=%g' % (.01/2**k), 'q=%.6f' % (1.15**(.5**k)), 't1=%g' % (1e-4/2**k), 'lay=%g' % (lay*(.6 if fine else 1)), 'h=%g' % (.25 if fine else .35), 'eps=%g' % (.005 if fine else .01)]
while J or run:
    for p, j, f in run[:]:
        if p.poll() is not None: run.remove((p, j, f)); bad += p.returncode != 0; print(j, 'code', p.returncode, 'at', round(time.time()-t0), 's', flush=True)
    while J and len(run) < N: j = J.pop(0); f = open('out/%s.log' % j.replace(':', '_'), 'w'); run.append((subprocess.Popen(cmd(j), stdout=f, stderr=subprocess.STDOUT), j, f))
    time.sleep(1)
sys.exit(bad > 0)
