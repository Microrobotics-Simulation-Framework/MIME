"""What a law is. It never names another law, and the solver never names a law.
role: 'storage', 'dissipation', 'exchange', 'load'. A law may offer
  wants()          {field: 'rest'}: functions it needs from a field in its stuff
  scale(rate)      {field: (weight on the value, weight on slopes)}: sets the thinnest layer
  rows(q)          [Row]: energy = half the sum over points of weight x (row - target)^2
  names            names of the quantities it gives
  gives(q)         {quantity: values at the points}: added up over all givers of that name
  again(vals)      factor on the weights from the rows' values at the last answer (weights that depend on the answer)
flags: case = i: gives count in load case i only (None: in the run). live = True: rows or gives read the present answer.
Core quantity 'loss': twice the energy rows of all laws of role 'dissipation', power per volume."""
import numpy as np
LOSS = 'loss'
class Row:
    """A: {field: array (points, columns)}; w: weight at the points; to: target at the points (0: none)"""
    def __init__(s, A, w, to=None): s.A, s.w, s.to = A, w, to
class Law:
    role = 'storage'; names = (); case = None; live = False; again = None
    def wants(s): return {}
    def scale(s, rate): return {}
    def rows(s, q): return []
    def gives(s, q): return {}
class At:
    """what a law sees at points of one stuff (or of one face). x points; n, normal out of the stuff (faces only); rate = 1 / step; r the stuff"""
    def __init__(s, sp, r, x, w, B, old, n=None): s.sp, s.r, s.x, s.w, s.B, s.before, s.n, s.rate, s.z, s.sum, s.tmp = sp, r, x, w, B, old, n, sp.rate, None, {}, {}
    def value(s, f): return s.B[f][1]
    def slope(s, f): return s.B[f][2]
    def now(s, f, what='value'):
        """present answer of a field at the points; 0 before the first solve"""
        ix, v, D = s.B[f]; A = v if what == 'value' else D; return A@s.z[ix] if s.z is not None else np.zeros(A.shape[:-1])
    def old(s, f, what='value'):
        """answer of the step before at the place the matter came from (sp.foot); 0 without one"""
        k = ('old', f, what)
        if k not in s.tmp: s.tmp[k] = np.zeros((s.B[f][1] if what == 'value' else s.B[f][2]).shape[:-1]) if s.before is None else s.before.recall(f, s.sp.foot(s.x, s.r), s.r, what)
        return s.tmp[k]
    def stored(s, name): return s.before.memory[(s.r, name)](s.sp.foot(s.x, s.r)) if s.before is not None else None
    def read(s, name): return s.sum.get(name, 0.)
