"""bspin.py OUT p n deg..: slow flow, box in the middle of a cube room 4 x 4 x 4, by a boundary integral."""
import json, sys
import numpy as np
import bi
from lean import rot
o = {}
for d in sys.argv[4:]:
    B = bi.BI([bi.box(-1, (2, 2, 2), (2, 2, 2), np.eye(3), int(sys.argv[3])), bi.box(0, (2, 2, 2), (.75, .6, .5), rot((0, 0, 1), np.radians(float(d))), int(sys.argv[3]))], [((2, 2, 2), 1.0)], int(sys.argv[2])); o[d] = B.R.tolist(); print(d, np.round(np.diag(B.R), 4), flush=True); json.dump(o, open(sys.argv[1], 'w'))
