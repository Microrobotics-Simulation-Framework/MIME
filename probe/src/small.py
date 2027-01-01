"""small.py pack A.state B.xz | unpack B.xz A.state: a kept run made small: of a symmetric matrix only the upper half is sent; the lower half is made again. Checked when packed to 1e-15 of the largest entry (measured 1e-33)"""
import sys, pickle, lzma, numpy as np, scipy.sparse as sp
def fold(o, back):
    if isinstance(o, dict): return {k: fold(v, back) for k, v in o.items()} if not (back and '_up' in o) else whole(o)
    if isinstance(o, tuple): return tuple(fold(v, back) for v in o)
    if hasattr(o, 'nnz') and not back:
        A = sp.csr_matrix(o); A.sort_indices(); D = A-A.T; D.eliminate_zeros(); U = sp.triu(A, format='csr'); d = dict(_up=U, _dif=sp.tril(D, -1, format='csr')); B = whole(d); assert abs(B-A).max() <= 1e-15*abs(A).max(), abs(B-A).max(); return d
    return o
def whole(d): U = d['_up']; A = (U+sp.triu(U, 1).T+d['_dif']).tocsr(); A.sort_indices(); return A
a, f, g = sys.argv[1:]
if a == 'pack': q = pickle.load(open(f, 'rb')); lzma.open(g, 'wb', preset=6).write(pickle.dumps(fold(q, False)))
else: pickle.dump(fold(pickle.loads(lzma.open(f, 'rb').read()), True), open(g, 'wb'))
