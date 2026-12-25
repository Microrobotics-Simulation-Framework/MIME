"""numbers held if the first code applied its equations cell by cell from triangles instead of a gathered matrix. python tri.py SEED NAMES H,H"""
import sys, json, numpy as np, gen, present, run
from iface import *
for sc in run.pick(sys.argv[1], sys.argv[2], False):
    for h in map(float, sys.argv[3].split(',')):
        S = present.space(sc, pose(sc, 0.), h, [x*h for x in sc['off']]); T = S.T.tocsr(); m = np.bincount(S.pc, minlength=S.npc); own = np.zeros(S.npc, int)
        for b in S.bx: own[b['set']] += 1
        cells = {}
        for p in np.where(S.has)[0]: cells.setdefault(S.leaf[p], []).append(p)
        tri = rows = 0; by = {}
        for i, ps in cells.items():
            c = np.unique(np.concatenate([T[9*p:9*p+9].indices for p in ps])); o = len({k for k, b in enumerate(S.bx) for p in ps if p in b['set']}) if i in S.arc or own[ps].any() else 0
            n = 2*len(c)+6*o+S.nm; r = 3*int(m[ps].sum()); tri += n*(n+1)//2 if r >= n else r*n-r*(r-1)//2; rows += 3*len(ps)*n
        c = present.count(S, full=False); print(json.dumps(dict(scene=sc['name'], h=h, tri=int(tri), rows=int(rows), joins=int(held(S.C+__import__('scipy.sparse').sparse.eye(S.C.shape[0]))), gathered=c['matrix'], cells=len(cells), unknowns=c['unknowns'])), flush=True)
