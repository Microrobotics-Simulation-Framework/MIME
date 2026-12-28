"""NOT form 1: a third change, for information. The end of a foreign coat's reach, 1 - d/w, is told as its own argument."""
import sys, numpy as np, lay
BASE = lay.Model
class Model(BASE):
    def args(s, x, own, D, H, V):
        return BASE.args(s, x, own, D, H, V) + [np.clip(1 - D[k] / s.w, 0, s.fade) / s.fade for k in range(len(s.bd)) if own != k + 1]
if __name__ == '__main__': lay.Model = Model; exec(open('run.py').read())
