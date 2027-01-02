"""lean.py: the same sums with less memory: a group of points that share their functions is cut into groups of at most 12,000 (near a contact one group holds millions). The sum over a group is a plain sum over its points, so the numbers are the same to roundoff (GAPS 16)."""
import numpy as np, form as fm
pieces = fm.Form.pieces
def _pieces(s, v, size=12000):
    p = pieces(s, v); g = p['grp']; n = np.diff(g)
    if n.max() > size: p['grp'] = np.concatenate([np.arange(a, b, size) for a, b in zip(g[:-1], g[1:])]+[g[-1:]])
    return p
def on(): fm.Form.pieces = _pieces
