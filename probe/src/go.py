"""python go.py form case h steps [rho] [bad] [stop] [shift] -> rows in <form>_<case>_<h>_<steps>[...].jsonl"""
import sys, scn
a = sys.argv[1:]; f, name, h, n = a[0], a[1], float(a[2]), int(a[3]); rho = float(a[4]) if len(a) > 4 else 1.; bad = float(a[5]) if len(a) > 5 else 1.; stop = int(a[6]) if len(a) > 6 else None; sh = float(a[7]) if len(a) > 7 else 0.
m = __import__({'P': 'cp', 'Z': 'cz', 'I': 'cz', 'R': 'cr'}[f])
if f == 'I': m.IMAGE = m.DISC = True
mk = m.Step if bad == 1 else (lambda *q: m.Step(*q, bad=bad))
with open('_'.join(a).replace('/', '')+'.jsonl', 'w') as o: scn.run(scn.Case(name), mk, h, (.13+sh, .27+.61*sh), n, rho=rho, out=o, stop=stop)
