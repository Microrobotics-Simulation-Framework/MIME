"""the control form on one uniform lattice, no small cells: must fail near walls"""
import present, p4cells
class Flat(p4cells.Ratio):
    def __call__(s, X, H): return 0*super().__call__(X, H)
present.Ratio = Flat; MOST = present.MOST
from present import rest
