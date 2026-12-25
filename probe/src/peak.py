"""peak.py OUT CASE MODE: resident peak of one solver alone, from the scene to the last step, no direct solve in the process. MODE wet (j2.py) or old (the unchanged solver)"""
import sys, os, json, time, numpy as np
import cases, own
def _needs(): import j2, slots, disc, lu
out, case, mode = sys.argv[1:4]; os.makedirs(out, exist_ok=True); sys.argv = ['j2.py', out, case, '--modes', 'wet', '--limit', '30']; r0, m0 = cases.radius, cases.make
cases.radius = lambda n: own.radius(n) if n[0] in 'yvu' else r0(n)
cases.make = lambda n: own.on_region(int(n[2:])) if n[0] == 'u' else own.rig(n) if n[0] in 'yv' else m0(n)
os.environ['BODY_R'] = str(cases.radius(case))
def st(k): return next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k))
s = open('j2.py').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
rep("A, lev = Y.sparse_root(), leaf_level(Y)", "A = lev = None")
rep("            U, inf = truth(Y, P, A, lev, f, *d)\n", "            U, inf = np.zeros((Y.n, 6)), dict(last=[0.], force=[0.])\n")
rep("            DU = A @ U\n", "            DU = np.zeros((1, 6))\n")
rep("fn = f + RAUG * (lev.G.T @ Y.G4) if not TH else f", "fn = f")
rep("            tr['size'] = nr(tr['DU'])\n", "            tr['size'] = np.ones(6)\n")
rep("\n\nmain()", "\n")
g = dict(__name__='x'); base = None; t = time.time()
if mode == 'wet':
    exec(compile(s, 'j2.py', 'exec'), g); base = st('VmRSS'); g['main']()
else:
    from disc import Disc; from levels import Solver; from loop import Sys, block_cg; import slots, scipy.sparse.linalg
    base = st('VmRSS'); dc = Disc(cases.make(case)); dc.assemble(); sv = Solver(dc, lambda *x: None); block_cg(Sys(sv), dc.F, dc.G, limit=12, keep=False)
o = dict(case=case, mode=mode, base=base, peak=st('VmHWM') - base, whole=st('VmHWM'), t=time.time() - t); json.dump(o, open('%s/peak_%s_%s.json' % (out, case.replace(':', '_'), mode), 'w')); print(o)
