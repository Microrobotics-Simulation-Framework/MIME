"""One tiny arm: a sparse solve with a known answer, so a wrong environment shows."""
import json
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

n = 200
a = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsc()
x = np.sin(np.arange(n) / 7.0)
error = float(np.abs(sla.spsolve(a, a @ x) - x).max())
pathlib.Path("out").mkdir(exist_ok=True)
pathlib.Path("out/smoke.json").write_text(json.dumps({"max_error": error, "ok": error < 1e-9}) + "\n")
print("max error", error)
