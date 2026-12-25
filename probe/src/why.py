"""why.py CFG POSE L OUT [h m]: which stored part of the slot solver loses rows: its patches' writing, its transfers and roots, its tree, or the lean loop.
The unchanged loop, and the slot solver with parts taken from the unchanged code, one change at a time."""
import sys, time
import numpy as np
import levels, pair
from disc import Disc
from slots import Slots, Plain, cg, FORM
from run import write


def main(cfg, p, L, out, h=1.0, m=3.0):
    t0 = time.time()
    dc = Disc(pair.make(cfg, p, L, h, m))
    dc.assemble()
    sv = levels.Solver(dc, lambda *a: None)
    P = Plain(sv)
    rec = dict(cfg=cfg, pose=p, L=L, arms={})

    def go(name, S, lean):
        H = cg(S, limit=20, lean=lean)[2]
        w = [x['whole'] for x in H]
        rec['arms'][name] = dict(whole=w, rows=[x['rows'] for x in H], steps8=next((k for k, x in enumerate(w) if x < 1e-8), None))
        print(cfg, p, L, '%-44s' % name, 'steps', rec['arms'][name]['steps8'], 'floor %.1e' % min(w), 'rows start %.1e first %.1e worst %.1e' % (H[0]['rows'], H[1]['rows'], max(x['rows'] for x in H)), round(time.time() - t0), flush=True)
        write(rec, out)
    go('unchanged', P, False)
    go('unchanged, reordered', pair.Reordered(sv), False)
    go('unchanged, lean loop', P, True)
    d = Disc(pair.make(cfg, p, L, h, m))
    d.cf.update(dc.cf)
    d.assemble()
    S = Slots(d)
    go('slots', S, True)
    go('slots, loop as it was', S, False)
    own = [v.patches for v in S.lv]
    theirs = [q for pt in sv.patch[:-1] for q in pt]
    for k, name in (('full', 'slots, patches as they were (dense)'), ('echelon', 'slots, factor from their patches'), ('long', 'slots, factor made in long doubles')):
        j = 0
        for v, o in zip(S.lv, own):
            v.patches = [(C, cs, FORM[k](theirs[j + i][1])) for i, (C, cs, _) in enumerate(o)]
            j += len(o)
        go(name, S, True)
    for v, o in zip(S.lv, own):
        v.patches = o
    S.start = P.start
    go('slots, start of the unchanged', S, True)
    del S.start
    S.treeT = P.treeT
    go('slots, tree transpose of the unchanged', S, True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], *map(float, a[5:7]))
