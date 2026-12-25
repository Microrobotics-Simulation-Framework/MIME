import cProfile, pstats, time, numpy as np, form, iface
from run1 import *
sc = {**examples(), **own()}
form.path(sc['o-close'], 1., dt=.02, steps=1); p = cProfile.Profile(); p.enable(); form.path(sc['o-close'], 1., dt=.02, steps=4, t0=.1); p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(28)
