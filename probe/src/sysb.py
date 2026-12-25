import numpy as np, scipy.sparse as sp, lf, mg, refs, light, use, bx, gc

class Sys:

    def __init__(s, pose, L, m, h, ecc, w='box:parts:block', tol=1e-10, patch='star', every=False, null='drop', mgon=True, log=None, ng=4, nq=8):
        s.S, _, s.d = light.build(pose, L, m, 100.0, h, ecc)
        S = s.S
        Lf = lf.Leaf(S, s.d)
        s.w = w
        s.eps0 = None
        s.pmin = float((S.piv[:, 0] / (S.h0 / 2.0 ** Lf.lv) ** 3).min())
        if w == 'plain':
            s.eps0 = use.balance(S, Lf)
        elif w != 'raw':
            Lf.D = Lf.Dt = Lf.B = Lf.Bt = Lf.gather = Lf.bload = None
            gc.collect()
            b, r, sc = w.split(':')
            Lf = bx.BLeaf(S, s.d, Lf, b, r, sc, ng=ng, nq=nq)
            Lf.Braw = Lf.rawB = None
            gc.collect()
        s.Lf = Lf
        s.nk = Lf.nk
        s.B = Lf.B
        s.aB = abs(Lf.B)
        s.g = S.ge
        s.ref = refs.drag(3, 7, ecc)
        if mgon:
            s.M = mg.MG(S, Lf, tol=tol, patch=patch, every=every, null=null, log=log)
