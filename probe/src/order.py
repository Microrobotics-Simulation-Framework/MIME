"""order.py PROG: self-differences of the end push and the end amounts' force in disc-glide, one coarse grid, steps T/4, T/8, T/16, T/32"""
import json, subprocess, sys, numpy as np
p = sys.argv[1]; lev = sys.argv[2]; E = {}
for n in (4, 8, 16, 32):
    f = 'out/ord_%s_%d.json' % (p, n); subprocess.run([sys.executable, 'run11.py', 'disc-glide', sys.argv[3] if len(sys.argv) > 3 else 'FLAGSHIP', repr(.4/n), f, 'prog='+p, 'who=rad', 'steps=%d' % n, 'law=.1', 'lay=1', 'side=1', 'nr=32', 'level='+lev, 'passes=3'], capture_output=True); R = json.load(open(f))['rows'][-1]; E[n] = np.array([R['force'][0], R['energy']]); print(n, E[n], 'book %.1e' % R['book'], flush=True)
d = [abs(E[a]-E[2*a]) for a in (4, 8, 16)]; print(p, 'differences', d, 'order', [np.log2(d[i]/d[i+1]).round(2).tolist() for i in (0, 1)])
