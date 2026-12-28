"""volume grows with a plain field: gives 'volume rate' = b x change of the field / step"""
from core import Law
class Swell(Law):
    role = 'exchange'; names = ('volume rate',); live = True
    def __init__(s, b, field): s.b, s.f = b, field
    def gives(s, q): return {'volume rate': s.b*q.rate*(q.now(s.f)-q.old(s.f))}
