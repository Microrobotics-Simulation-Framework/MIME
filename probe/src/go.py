"""python go.py OUT.jsonl CASE ARM ZERO key=val ... POSE ...     one JSON line a pose: the records of every motion.
ARM: K (a weight a level), B0 (one weight, leaf cells, Bernstein form), N0 (the same span, nodal form).  ZERO: space.ZERO 0, 1, 2.  keys: options of model.OPT or soft.OPT; q = h and scale together.
POSE: public<i>; named:<name>; v:<x>,<y>,<angle>,<s>: a lattice vertex s to the fluid side (up) of the point x, y;  t:<x>,<y>,<angle>,<s>: the point x, y lies s BEFORE a lattice line X = const (a corner that is lowest in X reaches s over the line);  u: the same, s BEYOND the line (a corner that is highest)"""
import sys, json, time, os, traceback
import numpy as np, model as M, space as SP, cases25 as C, run25
def pose_of(k, a):
    if a.startswith('public'): return C.poses(k)[int(a[6:])]
    if a.startswith('named:'): return C.named_poses(C.CASES[k])[a[6:]]
    t, z = a.split(':'); x, y, g, s = (float(v) for v in z.split(',')); c, i = np.cos(g), np.sin(g)
    if t == 'v': y = y + s; return float((x * c + y * i) % 1.), float((-x * i + y * c) % 1.), g
    return float((x * c + y * i + (s if t == 't' else -s)) % 1.), float((-x * i + y * c - .37) % 1.), g
if __name__ == '__main__':
    out, k, arm, zero = sys.argv[1:5]; SP.ARM, SP.ZERO = arm, int(zero); kw = {}
    for a in sys.argv[5:]:
        if '=' in a:
            n, v = a.split('='); v = float(v)
            if n == 'grade': SP.GRADE = int(v); arm += 'g'; continue
            kw.update(dict(h=v, scale=v) if n == 'q' else {n: v}); continue
        p = pose_of(k, a); t = time.time()
        try: R = run25.run(C, k, p, **kw)
        except Exception as e: traceback.print_exc(limit=4); R = [dict(case=k, error=repr(e)[:300])]
        for r in R: r.update(pose_name=a, arm=arm, zero=int(zero), set=dict(kw), pose=[float(z) for z in p])
        open(out, 'a').write(json.dumps(R) + '\n'); r = R[0]
        print(k, arm, zero, a, kw, r.get('error', ''), 'L', r.get('levels'), 'n', r.get('unknowns'), 'stop', r.get('stop_reached'), 'it', r.get('iters'), 'piv', r.get('least_pivot'), 'tiny', r.get('tiny'), 'zero', r.get('zeroed'), 'res', r.get('residual'), round(time.time() - t), 's', r.get('peak_GB'), 'GB', flush=True)
