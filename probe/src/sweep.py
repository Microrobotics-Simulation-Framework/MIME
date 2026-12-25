"""python sweep.py SET PART NPARTS: runs the cases of a set, one json line each, into out/SET_PART.jsonl"""
import sys, json, os, e1
RAT = [(1., .125), (1., .25), (1., .5), (1., 1.), (.5, 1.), (.25, 1.), (.125, 1.)]   # (h, H): mesh 8 times finer to 8 times coarser
MAT = [('soft', 1., 1.), ('soft', 100., 1.), ('soft', 1., .5), ('soft', 1., 2.), ('gas', 1., .5), ('gas', .2, .5), ('gas', 5., 1.)]
def cases(s):
    c = []
    if s == 'brk':      # 500 steps
        for kind, k, rho in MAT:
            for nu in (.05, .005):
                for h, H in RAT:
                    for r, v in (('U', ''), ('A', ''), ('C', ''), ('V', ''), ('U', 'nosqrt')): c.append((r, kind, k, rho, nu, h, H, .04, 500, 8., v))
    if s == 'str':      # a strand thinner than a cell, 500 steps
        for kind, k, rho in MAT:
            for length, H in ((.3, .15), (.3, .0375), (.05, .025)):
                for r, v in (('U', ''), ('A', ''), ('C', ''), ('V', ''), ('U', 'nosqrt')): c.append((r, kind, k, rho, .05, 1., H, .04, 500, length, v))
    if s == 'dt':       # fixed end time 4
        for kind, k, rho in (MAT[0], MAT[4]):
            for h, H in ((1., .25), (1., .5), (1., 1.), (.5, 1.), (.25, 1.)):
                for dt in (.08, .04, .02, .01, .005, .0025):
                    for r in 'UACV': c.append((r, kind, k, rho, .05, h, H, dt, int(round(4 / dt)), 8., ''))
    if s == 'err':      # space error at a small fixed dt
        for kind, k, rho in (MAT[0], MAT[4], MAT[1]):
            for b in (1., .5):
                for h, H in RAT:
                    for r in 'UCV': c.append((r, kind, k, rho, .05, b * h, b * H, .0025, 1600, 8., ''))
    if s == 'errs':     # the same for the strand
        for kind, k, rho in (MAT[0], MAT[4]):
            for h in (1., .5, .25):
                for r in 'UCV': c.append((r, kind, k, rho, .05, h, .075, .0025, 1600, .3, ''))
    if s == 'ref':      # references, all sizes 16 times finer than the coarsest
        for kind, k, rho in (MAT[0], MAT[4], MAT[1]):
            for r in 'UV':
                c.append((r, kind, k, rho, .05, .0625, .0625, .0025, 1600, 8., '')); c.append((r, kind, k, rho, .05, .125, .125, .0025, 1600, 8., ''))
        for kind, k, rho in (MAT[0], MAT[4]):
            for r in 'UV': c.append((r, kind, k, rho, .05, .0625, .01875, .0025, 1600, .3, '')); c.append((r, kind, k, rho, .05, .125, .0375, .0025, 1600, .3, ''))
    if s == 'gq':       # the load without the cut at the old field's kinks: is the proof lost, and how fast does it come back with points?
        for kind, k, rho in (MAT[0], MAT[4]):
            for nu in (.05, 0.):
                for h, H in ((1., .5), (.25, 1.)):
                    for dt in (.04, .01):
                        for v in ('', 'gq2', 'gq3', 'gq4', 'gq8', 'gq16'): c.append(('U', kind, k, rho, nu, h, H, dt, 500, 8., v))
    return c
if __name__ == '__main__':
    s, p, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs('out', exist_ok=True)
    with open('out/%s_%d.jsonl' % (s, p), 'w') as f:
        for i, c in enumerate(cases(s)):
            if i % n != p: continue
            try: o = e1.run(*c)
            except Exception as ex: o = dict(zip('rule law k rho0 nu h H dt steps length variant'.split(), c), error=repr(ex)[:200])
            f.write(json.dumps(o) + '\n'); f.flush()
