"""The scene bank at rest: plain lattice splines times one wall factor (cut-off of two cells, or whole room), six lattice places. python bank.py OUT KINDS GAPS CELLS DEGREES [NQ]"""
import sys, json, time, numpy as np
import slim, scene
from slim import Case, REF, err, names
import os; FACS = os.environ.get('FACS', 'cut,room,long,rich').split(','); DL = float(os.environ.get('DL', 1e3)); NL = int(os.environ.get("NL", 6)); LAT = [(25., .37, .21), (0., .05, .62), (0., .5, .9), (45., .71, .13), (12., .93, .48), (0., .24, .33)]
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); nq = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    for kind in sys.argv[2].split(','):
        for g in map(float, sys.argv[3].split(',')):
            if (kind, g) not in REF: continue
            nb = len(scene.scene(kind, g)[1]) + 1
            for h in map(float, sys.argv[4].split(',')):
                for il, (th, sx, sy) in enumerate(LAT[:NL]):
                    for p in map(int, sys.argv[5].split(',')):
                        for fac, f in [z for z in (('cut', 'c'), ('room', 'w'), ('long', 'c'), ('longS', 'S'), ('longB', 'B')) if z[0] in FACS] + ([('rich', 'BQ')] if 'rich' in FACS and p == 2 and h == 1 and il < 2 else []):
                            t = time.time(); need = [f] if f in 'cw' else names(f, nb)
                            try: C = Case(kind, g, h, need, p=p, D=2., abs_D=1e4 if fac == 'room' else DL if fac[:4] == 'long' else None, th=th, sh=(sx, sy), nq=nq, small=.1); R, n = C.solve(need); e = err(R, REF[kind, g], kind); r = dict(e=e, n=n, pts=C.npt)
                            except Exception as x: r = dict(stop=repr(x)[:80])
                            r.update(kind=kind, g=g, h=h, lat=il, p=p, fac=fac, nq=nq, t=round(time.time() - t, 1)); out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)
