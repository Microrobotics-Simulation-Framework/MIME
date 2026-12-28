"""two motions meet on a face: friction k along it; across it a stiff tie (a number, not exact)"""
from core import Law, Row
class Slip(Law):
    role = 'dissipation'
    def __init__(s, k, tie, a, b): s.k, s.tie, s.a, s.b = k, tie, a, b
    def rows(s, q):
        n = q.n.T; A, B = q.value(s.a), q.value(s.b); on = lambda V, e: V[0]*e[0][:, None]+V[1]*e[1][:, None]; t = (-n[1], n[0]); return [Row({s.a: on(A, t), s.b: -on(B, t)}, s.k), Row({s.a: on(A, n), s.b: -on(B, n)}, s.tie)]
