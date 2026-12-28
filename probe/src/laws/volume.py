"""resistance to a change of volume other than the given one ('volume rate', 1/s). K: Pa s, or stiffness x step"""
from lawbase import Law, Row
class Volume(Law):
    role = 'dissipation'
    def __init__(s, K, field='v'): s.K, s.f = K, field
    def wants(s): return {s.f: 'rest'}
    def rows(s, q): D = q.slope(s.f); return [Row({s.f: D[0, 0]+D[1, 1]}, s.K, q.read('volume rate'))]
