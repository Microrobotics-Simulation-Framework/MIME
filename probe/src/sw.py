"""sweeps: python sw.py OUT shapes gaps cells laws [n=6 sub=2 fit=0 slope=1 G=1,.75,..]. Rounded box ('round', corner radius .2; 'roundt' turned .1) has no fitted reference: raw numbers only."""
import sys, json
import f2
from f2 import *
SH.update(round=lambda g: box(g, 0, .2), roundt=lambda g: box(g, .1, .2)); out = sys.argv[1]; shapes = sys.argv[2].split(','); gaps, hs = ([float(z) for z in sys.argv[k].split(',')] for k in (3, 4)); laws = sys.argv[5].split(','); kw = dict(z.split('=') for z in sys.argv[6:]); f2.SLOPE = float(kw.get('slope', 1)); res = []
for s in shapes:
    for g in gaps:
        Rr = np.array(json.load(open('ref_%s.json' % s))['%g' % g]['R']) if s in ('disc', 'level', 'tilt') else None
        for h in hs:
            for G in [float(z) for z in kw.get('G', '1').split(',')]:
                for law in laws:
                    o = dict(fit=int(kw.get('fit', 0)), n=int(kw.get('n', 6)), sub=int(kw.get('sub', 2)), G=G); R, i = solve(SH[s](g), h, law, **o); w, e = score(R, Rr) if Rr is not None else (float('nan'), [float(R[k, k]) for k in range(3)])
                    res.append(dict(shape=s, gap=g, h=h, law=law, slope=f2.SLOPE, worst=w, slide=e[0], push=e[1], spin=e[2], R=R.tolist(), **o, **i)); json.dump(res, open(out, 'w'))
                    print('%-6s gap %-5g h %-6.4g g/h %-5.3g G %-4g slope %g n%d %-3s worst %8.2f slide %10.6g push %10.6g spin %10.6g' % (s, g, h, g/h, G, f2.SLOPE, o['n'], law, w, *e), 'unpaid %.1e rowres %.1e big %.1e' % (i['unpaid'], i['rowres'], i['big']), flush=True)
