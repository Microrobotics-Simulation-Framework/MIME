"""finding 8, one spike: S6b's path from t0 on, started with the fluid at rest, dt as given; step noise near the place where the record jumps.  python -B spike.py POSE T0 DT STEPS name=v,.. ..."""
import sys, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cases25 as C, motion
p, t0, dt, n = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); c = dict(C.CASES['S6b.N0.1']); P = c['pose']; z = P(t0); c.update(pose=lambda t: P(t0 + t), bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
for a in sys.argv[5:]:
    kw = {k: float(v) for k, v in (q.split('=') for q in a.split(',') if q)}; r = motion.run(c, C.poses('S6b.N0.1')[p], dt=dt, steps=n, **{'direct': 1, **kw})[0]; F = np.array(r['F']); d = np.linalg.norm(np.diff(F, 3, axis=0), axis=1) / np.sqrt(20) / 1037; k = np.argsort(-d[12:])[:4] + 12
    print(a, 'noise, median %.1e, largest (time, size)' % np.median(d[12:]), [(round(t0 + (i + 2) * dt, 4), float('%.2g' % d[i])) for i in k], 'mean F %s' % np.round(F[-10:].mean(0), 2), round(r['seconds']), 's', flush=True)
