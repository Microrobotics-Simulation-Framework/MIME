"""face numbers as frozen, at the integration the adapter settled on (fine .6, 5 points a direction); FN_* change it for checks"""
import os, resource, mform_faces as A
FINE, DP, CUT = float(os.environ.get('FN_FINE', .6)), int(os.environ.get('FN_D', 5)), float(os.environ.get('FN_CUT', 1e-11))
if os.environ.get('FN_LEAN', '1') == '1':
    import mesh_lean; mesh_lean.feature = A.ME.feature; A.ME.build = mesh_lean.build
def solve(sc, h=1., off=(.37, .21), old=None):
    o = A.solve(sc, h, off, old, fine=FINE, d=DP, cut=CUT); o.info['gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6; o.info['points'] = o.points; return o
