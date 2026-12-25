import numpy as np
from lay3 import Slab
np.set_printoptions(linewidth=220, precision=3)
for n in (4, 6):
  for e in (0.5, 1e-6):
    s = Slab(n, [e, 1.0, 0.63]); st = s.stars(); hi = s.tubes(flat=False); al = s.tubes()
    num = lambda pat: sum(Y.size for C, Y, _ in pat)
    for name, pat in (('stars', st), ('high tubes alone', hi), ('all tubes alone', al), ('stars + high tubes', st + hi)):
        ev = s.spectrum(pat); print('n %d e %.0e %-20s zeros %d, least nonzero %.2e, next %s, top %.2f, dense kernel numbers %d' % (n, e, name, (abs(ev) < 1e-9).sum(), ev[abs(ev) > 1e-9][0], np.array2string(ev[abs(ev) > 1e-9][1:4]), ev[-1], num(pat)), flush=True)
