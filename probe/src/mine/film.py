"""a thin film on a face between two stuffs that each have their own field: passes k x (difference)"""
from core import Law, Row
class Film(Law):
    role = 'exchange'
    def __init__(s, k, a, b): s.k, s.a, s.b = k, a, b
    def rows(s, q): return [Row({s.a: q.value(s.a), s.b: -q.value(s.b)}, s.k)]
