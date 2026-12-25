"""chain2.py out.jsonl key=val .. fam:i ..: chain.py with keys prune=1 (functions no longer needed are dropped before the check), plane=1 (channel scenes: flux row at one plane),
lev=a (a box of 4 cells a side, from lattice cell a on, one level finer), step, count"""
import sys, json, numpy as np
import chain, score, score2, score4
kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a); chain.PRUNE[0] = kw.get('prune') == '1'; old = score.setup
def setup(rig, pl, H, *a):
    if 'lev' in kw: q = int(kw['lev']); rig.L = 1; rig.o = [np.zeros(3, int), 2 * np.array([q, q, q])]; rig.n = [rig.n0, 8]
    s = old(rig, pl, H, *a); score2.CUR[0] = s; print('k0', int(s.onleaf.max()), 'leaves', s.nl, flush=True); return s
score.setup = setup
if kw.get('plane') == '1': score.Direct = score4.Direct4
for c in [a for a in sys.argv[2:] if '=' not in a]:
    try: chain.go(sys.argv[1], c, float(kw.get('step', .1)), int(kw.get('count', 4)))
    except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
