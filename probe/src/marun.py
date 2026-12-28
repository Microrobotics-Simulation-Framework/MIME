"""python marun.py FORM h out.jsonl NAME FIRST LAST : some steps of an open march, form and reference"""
import sys, json, time, importlib, numpy as np, mscene as ms, mmarch, mref
f, h, out, n, a, b = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
if n.startswith('scy'): import scx; q = scx.paths(0)[n.split('-')[2]][a:b]
else: q = ms.marches()[n][a:b]
F = importlib.import_module(f); t = time.time(); d = dict(form=f, march=n, h=h); d['a'] = mmarch.march(lambda sc, old: F.solve(sc, h=h, off=(.37, .21), old=old), q); d['r'] = mmarch.march(lambda sc, old: mref.solve(sc, .7, old), q); d['sec'] = round(time.time()-t); open(out, 'a').write(json.dumps(d)+'\n')
