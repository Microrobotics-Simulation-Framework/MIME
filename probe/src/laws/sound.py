"""sound pressure p with two storages. Squeeze: p^2 / K; Rush: slope^2 / density, through q, the pressure's sum over time (speed = - slope of q / density).
One step by the middle value m (trapezium): the least over m of  (m - p0)^2 / (2 K) + (step/2)^2 |slope of (m + (2/step) q0)|^2 / (2 density); then p1 = 2 m - p0, q1 = q0 + step m"""
from core import Law, Row
class Squeeze(Law):
    def __init__(s, K, field='p'): s.K, s.f = K, field
    def scale(s, rate): return {s.f: (1/s.K, 0.)}
    def rows(s, q): return [Row({s.f: q.value(s.f)}, 1/s.K)]
class Rush(Law):
    def __init__(s, density, field='p'): s.d, s.f = density, field
    def scale(s, rate): return {s.f: (0., .25/rate**2/s.d)}
    def rows(s, q): return [Row({s.f: D}, .25/q.rate**2/s.d) for D in q.slope(s.f)]
