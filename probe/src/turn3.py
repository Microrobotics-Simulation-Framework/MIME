"""3-D, one still solve a pose: resistance of a box turned by small angles past the lattice. python turn3.py OUT FAMILY A n ntet angles [key=value of the space]
FAMILY z: level box turned about the vertical (four faces pass at once); f: box first turned by 35 degrees about the vertical, then tipped about its own long side (only top and bottom pass);
g: a general tilt, control (nothing passes)."""
import json, resource, sys, time
import numpy as np
import rule, scenes
from lean import Box, Room, least, lengths
from lean import rot
out, fam, A, n, nt = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); T = [float(v) for v in sys.argv[6].split(",")]; more = dict((z.split("=")[0], eval(z.split("=")[1])) for z in sys.argv[7:]); half = tuple(more.pop("half", (.75, .5, .4))); h = more.pop("h", 1.); rows = []
for t in T:
    R = dict(z=rot((0, 0, 1), t), f=rot((np.cos(.61), np.sin(.61), 0), t) @ rot((0, 0, 1), .61), g=rot((1, 2, 3), .61 + t))[fam]
    b = Box((2.42, 2.13, 1.94), half, R); kw = dict(mu=1., rho=A, extra=0., fields="ap", ntet=nt, n=n, reach=1.5, gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=lengths(1., A, h, least=least(b, h)), sub=1, workers=4); kw.update(more); t0 = time.time()
    m = rule.Base(Room((0, 0, 0), (5, 4.4, 4)), b, h, carry="stand", **kw)
    if more.get("split") is False: m.space.look = lambda X, x: np.zeros((len(X), 3))      # control: still fluid before the step
    q = m.step(b, 1., V=np.eye(6)[0]); S = np.array(q["S"]); S = np.kron(np.eye(2), R).T @ S @ np.kron(np.eye(2), R)
    rows.append(dict(t=t, S=S.tolist(), n=q["unknowns"], pts=q["points"])); json.dump(dict(args=sys.argv[2:], layers=kw["layers"], rows=rows), open(out, "w"))
    print("%7.3f" % t, q["unknowns"], q["points"], " ".join("%.4f" % v for v in np.diag(S)), "%.0f s, %.1f GB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
