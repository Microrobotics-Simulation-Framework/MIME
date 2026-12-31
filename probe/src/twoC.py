"""twoC.py: twotri.py with the film factor: tables times f q (1 - f_c (1 - (1 - t)^2)), q = 1 / (DA + DB), no slope term; amounts at the skin stay nought (straight sides)"""
import os; os.environ['TAU'] = '0'; import sys, runpy, rule; from rule import *
old = Pair.fields
def fields(s, X):
    s.slope = False; o = list(old(s, X)); x, y = T.xy(X); DA, DB = [b.dist(x, y) for b in (s.A, s.B)]; fA, fB = fade(DA, FADE), fade(DB, FADE); q = (DA + DB).inv(); t = DA * q; o[2], o[3] = (fA * q * (1 - fB * (1 - (1 - t) * (1 - t)))).d2(), (fB * q * (1 - fA * (1 - t * t))).d2(); return tuple(o)
Pair.fields = fields; sys.argv = ['twotri.py'] + sys.argv[1:]; runpy.run_path('twotri.py', run_name='__main__')
