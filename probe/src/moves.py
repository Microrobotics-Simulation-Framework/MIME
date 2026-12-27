"""second differences of each load's power over 12 moves of 1e-3 cell, of P: python moves.py"""
import numpy as np,mscene as ms,mform_r6mt2 as f
p=np.array([np.diag(f.solve(s,1.).P) for s in ms.marches()['E1_small_moves'][:12]]); print(f.OPT['nq'],f.OPT['fine'],'second differences / P',np.abs(np.diff(p,2,axis=0)).max(0)/p.mean(0))
