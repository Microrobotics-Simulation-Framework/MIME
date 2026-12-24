import numpy as np, cases25 as C, model as M
_f = M.Frame(C.poses('S6b.N0.1')[2], 1.0)
_c = np.array([-2.5, -1.0]) + _f.w(np.array([0.31, 0.17]))
PATH = {1: C.CASES['S6b.N0.1']['pose'], 2: lambda t: C.path(t, tuple(_c), 0.3, np.deg2rad(25) + 0.37, 5.0, 1.0, 2.0)}
