"""a skin on a face that resists being stretched along itself: k (t . dv/ds)^2"""
from core import Law, Row
class Skin(Law):
    role = 'dissipation'
    def __init__(s, k, field='v'): s.k, s.f = k, field
    def rows(s, q): t = (-q.n[:, 1], q.n[:, 0]); D = q.slope(s.f); return [Row({s.f: sum(D[i, j]*(t[i]*t[j])[:, None] for i in (0, 1) for j in (0, 1))}, s.k)]
