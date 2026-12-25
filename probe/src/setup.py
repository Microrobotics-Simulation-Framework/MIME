"""setup.py MODE CFG POSE L OUT [h m]: memory of the set-up and of the loop, one solver alone in its process (MODE plain or slots)."""
import gc, resource, sys, time
from disc import Disc
from levels import Solver
from run import write
from slots import Slots, Plain, cg
from pair import make


def now():
    return int(open('/proc/self/statm').read().split()[1]) * 4096


def main(mode, cfg, p, L, out, h=1.0, m=3.0):
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    rec = dict(mode=mode, cfg=cfg, pose=p, L=L, start=now(), stages={})
    dc = Disc(make(cfg, p, L, h, m))
    dc.assemble()
    gc.collect()
    rec['stages']['discrete system'] = [now(), peak()]
    S = Plain(Solver(dc, lambda *a: None)) if mode == 'plain' else Slots(dc)
    del dc
    gc.collect()
    rec['stages']['solver'] = [now(), peak()]
    H = cg(S, limit=3, lean=mode == 'slots')[2]
    gc.collect()
    rec['stages']['loop'] = [now(), peak()]
    print(mode, cfg, p, L, {k: [round(x / 1e6) for x in v] for k, v in rec['stages'].items()}, H[-1]['whole'], flush=True)
    write(rec, out)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), a[5], *map(float, a[6:8]))
