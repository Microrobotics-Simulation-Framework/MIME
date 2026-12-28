"""drag of a skeleton that rises with what the liquid carries: k exp(b c) |v|^2 (c: a plain field, read at the last answer)"""
import numpy as np
from core import Law, Row
class Clog(Law):
    role = 'dissipation'
    def __init__(s, k, b, c, field='v'): s.k, s.b, s.c, s.f = k, b, c, field; s.again = lambda y: np.exp(s.b*y[2])
    def scale(s, rate): return {s.f: (s.k, 0.)}
    def rows(s, q): return [Row({s.f: A}, s.k) for A in q.value(s.f)]+[Row({s.c: q.value(s.c)}, 0.)]
