"""a told amount of a named quantity: a number, or a function of place"""
import numpy as np
from core import Law
class Given(Law):
    role = 'load'
    def __init__(s, name, amount, case=None): s.name, s.amount, s.case, s.names = name, amount, case, (name,)
    def gives(s, q): return {s.name: np.broadcast_to(np.asarray(s.amount(q) if callable(s.amount) else s.amount, float), q.w.shape) if not callable(s.amount) else s.amount(q)}
