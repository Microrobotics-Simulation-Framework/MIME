"""flux down the slope of a plain field. k: number or 2 x 2 matrix (direction-dependent). power = True: k |slope|^2 is power per volume that turns into heat (electric field); else the flux only moves the amount"""
import numpy as np
from lawbase import Law, Row
class Conduct(Law):
    def __init__(s, k, field, power=False): s.f = field; s.role = 'dissipation' if power else 'exchange'; s.k = np.eye(2)*k if np.ndim(k) == 0 else np.array(k, float); s.L = np.linalg.cholesky(s.k).T
    def scale(s, rate): return {s.f: (0., np.linalg.eigvalsh(s.k)[0])}
    def rows(s, q): D = q.slope(s.f); return [Row({s.f: s.L[i, 0]*D[0]+s.L[i, 1]*D[1] if s.L[i, 0] else s.L[i, 1]*D[1]}, 1.) for i in (0, 1)]
