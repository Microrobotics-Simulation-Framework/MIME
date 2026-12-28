"""building aid. python try1.py flow|plain"""
import sys, time
from mcoat import *
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.conduct import Conduct
import tru
from scn import *
if sys.argv[1] == 'flow':
    for K in (None, 1., 1e2, 1e4, 1e8):
        t = time.time(); r = flow(sys.argv[2], float(sys.argv[3]), K, float(sys.argv[4]), fine=False); r['sec'] = round(time.time()-t); print(r, flush=True)
else:
    for J in (.01, 1., 1e2, 1e4): t = time.time(); r = plain(sys.argv[2], J, float(sys.argv[3]), fine=False); r['sec'] = round(time.time()-t); print(r, flush=True)
