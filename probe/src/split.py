"""split.py: a leaf whose fluid is in two pieces gets four rows (and its energy rows) for each piece; the functions stay the same."""
import numpy as np, fd, lf
from core import gauss
from scipy.ndimage import label, distance_transform_edt
src = open(fd.__file__).read(); a = src.index("@njit(parallel=True, cache=False)\ndef asm("); b = src.index("def strain_root")
s = src[a:b].replace("def asm(", "def asm_piece(").replace("npt, piv):", "npt, piv, lab, want):").replace("npt[c] = m\n", "m = keep_piece(P, W, m, x0, h, lab[c], want[c]); npt[c] = m\n")
g = dict(fd.__dict__)
exec('''
@njit(cache=False)
def keep_piece(P, W, m, x0, h, lab, want):
    if want == 0: return m
    n = lab.shape[0]; j = 0
    for q in range(m):
        i0 = min(n - 1, max(0, int((P[q, 0] - x0[0]) / h * n))); i1 = min(n - 1, max(0, int((P[q, 1] - x0[1]) / h * n))); i2 = min(n - 1, max(0, int((P[q, 2] - x0[2]) / h * n)))
        if lab[i0, i1, i2] == want:
            for i in range(3): P[j, i] = P[q, i]
            W[j] = W[q]; j += 1
    return j
''' + s, g); asm_piece = g['asm_piece']
def pieces(S, N=80):
    """for every cut leaf of two voxel pieces: the label of every voxel (empty voxels take the nearest piece)"""
    out = {}; t = (np.arange(N) + .5) / N; G = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1)
    for e, (K, x) in enumerate(S.leaf):
        h = S.h0 / 2**K; x0 = S.org + h * np.array(x); c = x0 + h / 2; r = h * .87; d0 = np.linalg.norm(c - S.C[0]) - S.R[0]; d1 = S.R[1] - np.linalg.norm(c - S.C[1])
        if d0 > r or d1 > r or min(d0, d1) > r: 
            if d0 > r and d1 > r: continue
        P = x0 + h * G; F = (((P - S.C[0])**2).sum(-1) > S.R[0]**2) & (((P - S.C[1])**2).sum(-1) < S.R[1]**2); lb, nl = label(F)
        if nl == 2:
            ix = distance_transform_edt(~F, return_distances=False, return_indices=True); out[e] = lb[tuple(ix)].astype(np.int8)
    return out
def split(S, d, ng=4, N=80):
    """gives S one leaf a piece; returns (labels for the leaf assembly, list of split leaves)"""
    pc = pieces(S, N); leaf, want, lab = [], [], []; z = np.zeros((1, 1, 1), np.int8)
    for e, x in enumerate(S.leaf):
        for w in ((1, 2) if e in pc else (0,)): leaf.append(x); want.append(w); lab.append(pc.get(e))
    S.leaf = leaf; S.want = np.array(want); S.nrow = 4 * len(leaf); lab = np.array([np.zeros((N,) * 3, np.int8) if l is None else l for l in lab]) if pc else np.zeros((len(leaf), 1, 1, 1), np.int8)
    S._ge, S._ce, S._piv, S._e0 = np.zeros((len(leaf), 4)), np.zeros((len(leaf), 4)), np.zeros((len(leaf), 3)), np.zeros(len(leaf)); cur = {}
    old = fd.asm; lv = np.array([k for k, x in leaf])
    def asm(I, K, *r):
        hk = r[0]; q = np.flatnonzero(lv == round(np.log2(S.h0 / hk))); assert len(q) == len(I); asm_piece(I, K, *r, lab[q], S.want[q]); o = r[-8:]; S._ge[q] = o[3]; S._ce[q] = o[4]; S._e0[q] = o[5]; S._piv[q] = o[7]
    fd.asm = asm
    try: Lf = lf.Leaf(S, d, ng=ng)
    finally: fd.asm = old
    S.piv = S._piv; S.one = S._ce.ravel() / np.linalg.norm(S._ce); S.ge = S.proj(S._ge.ravel()); S.e0 = float(S._e0.sum()); return Lf, [(e, [float(v) for v in S.piv[np.flatnonzero(S.want > 0), 0]]) for e in pc]
