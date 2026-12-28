"""Rest values by a boundary integral: python bref.py out.json p n names.."""
import json
import sys

import numpy as np

import bi
from poses import POSES

out, p, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
o = {}
for k in sys.argv[4:]:
    c, half, R = POSES[k]
    B = bi.BI([bi.box(-1, (4, 3, 3), (4, 3, 3), np.eye(3), n), bi.box(0, c, half, R, n)], [(c, 1.0)], p)
    o[k] = dict(R=B.R.tolist(), asym=B.asym, vol=B.vol)
    print(k, np.round(np.diag(B.R), 4), B.vol, flush=True)
    json.dump(o, open(out, "w"))
