"""closed-body sweeps: python swd.py <gap> <motion> <coarse|fine>; rows to out/disc_<gap>_<motion>_<set>.jsonl"""
import sys, json, os, disc, brk
g = float(sys.argv[1]); mo = sys.argv[2]; st = sys.argv[3]; os.makedirs('out', exist_ok=True)
brk.DENSE = 5000
fo = open('out/disc_%s_%s_%s.jsonl' % (sys.argv[1], mo, st), 'w')
def put(tag, **kw):
    r = disc.bracket(g, motion=mo, **kw); r['tag'] = tag; r['hp'] = disc.exact_hp(g); fo.write(json.dumps(r) + '\n'); fo.flush()
if st == 'coarse':
    for h in (0.25, 0.125, 0.0625): put('base', h=h)
    h = 0.125
    for sx, sy in ((0.37, 0.61), (0.5, 0.5), (0.0, 0.33)): put('shift', h=h, sx=sx, sy=sy)
    for sy in (1e-9, 1 - 1e-9, 1e-6, 1e-3): put('wall', h=h, sy=sy)
    import numpy as np
    for d in (1e-9, -1e-9, 1e-6):                      # a lattice line just under (d > 0) or over the disc's lowest point
        sy = (np.ceil(g / h) * h - g) / h + d; put('discmin', h=h, sy=sy % 1.0)
    put('cw2', h=h, cw=2.0, sides='U'); put('cw05', h=h, cw=0.5, sides='U'); put('harm', h=h, wform='harm', sides='U')
    put('K4', h=h, K=4, sides='L'); put('a025', h=h, a=0.25, sides='L'); put('a09', h=h, a=0.9, sides='L')
else:
    put('base', h=0.03125)
