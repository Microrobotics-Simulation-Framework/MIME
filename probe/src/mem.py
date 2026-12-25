"""mem.py OUT CASE FORM [--set 1/0] [--live] [--hold B] [--tag T]: one solver alone in its process from the scene to its stop, no direct solve. FORM old (before all repairs), wet (by faces), new (small memory).
Resident high-water mark, over the imports and with them; --live: bytes alive by tracemalloc, highest and at the end of the set-up. --set 1: blocks of 256 KiB and over get pages of their own. Rooms have no drag: six random forces."""
import argparse, ctypes, gc, json, os, sys, time, tracemalloc
import numpy as np
import cases, mine
ap = argparse.ArgumentParser(); A = ap.add_argument
A('out'), A('case'), A('form'), A('--set', type=int, default=1), A('--live', action='store_true'), A('--hold', type=float, default=0), A('--tag', default=''), A('--limit', type=int, default=60)
a = ap.parse_args(); mine.wrap(); os.makedirs(a.out, exist_ok=True); os.environ['CUT'] = '1e-12'; os.environ['BODY_R'] = str(cases.radius(a.case)); os.environ['LEAN_TRIM'] = str(a.set); TH = a.case.startswith('th:')
if a.set and a.form != 'new':
    c = ctypes.CDLL('libc.so.6'); c.mallopt(-3, 1 << 18), c.mallopt(-1, 1 << 18)
if a.form == 'new':
    import lean; from facemap import FaceMap
elif a.form == 'wet':
    import types, re                                                 # space.py as it was: without the line that spares the dictionaries
    s = open('space.py').read(); n = [l for l in s.split('\n') if '__slots__' in l]; assert len(n) == 1; m = types.ModuleType('space'); m.__file__ = 'space.py'; sys.modules['space'] = m; exec(compile(s.replace(n[0] + '\n', ''), 'space.py', 'exec'), m.__dict__)
    sys.argv = ['core.py', a.out, a.case]; import core
else:
    import slots, scipy.sparse.linalg
    from disc import Disc; from levels import Solver; from loop import Sys, block_cg


def st(k): return next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k))


gc.collect(); base, t0, c0, mark = st('VmRSS'), time.time(), time.process_time(), {}
if a.live: tracemalloc.start()


def at(name):
    if a.live: mark[name] = tracemalloc.get_traced_memory()
    else: mark[name] = (st('VmRSS') - base, st('VmHWM') - base)
    mark[name] += (time.process_time() - c0,)


force = lambda n, kd: np.random.default_rng(5).standard_normal((n, 6)) * np.sqrt(kd)[:, None]
rig = cases.make(a.case); L = rig.L; hold = np.ones(int(a.hold) // 8) if a.hold else None
if a.form == 'new':
    Y = lean.LDisc(rig); Y.assemble(); P = lean.face_map(Y, FaceMap); nl = Y.nl
    if TH: Y.load[...] = force(Y.n, Y.kd); d = np.zeros((len(Y.pi), 6)), np.zeros((3 * Y.nl, 6))
    else: d = P.fo.route(Y.net)[0], Y.gm
    S = lean.LSlots(Y); at('set-up'); at0 = time.process_time(); _, H, hit = lean.loop(S, Y, P, Y.load, d, a.limit, D0=Y.D0)
elif a.form == 'wet':
    Y = core.WDisc(rig, 'wet'); Y.assemble(); P = core.FaceMap(Y); nl = Y.nl
    if TH: Y.load[...] = force(Y.n, Y.kd); f, d = Y.load, (np.zeros((len(Y.pi), 6)), np.zeros((3 * Y.nl, 6)))
    else: f, d, _, _ = core.loads(Y, P)
    S = core.Slots(Y, 'long')
    for v in S.lv: v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
    S.T0 = S.last_rows = S.rowid = S.rowblk = None; at('set-up'); at0 = time.process_time()
    _, H, hit, _ = core.loop(S, Y, P, f, d, a.limit, dict(DU=0., size=np.ones(6), E=np.eye(6)), core.nr(f), 0)
else:
    Y = Disc(rig); Y.assemble(); nl = len(Y.leaves)
    if TH: Y.F[...] = force(Y.n, Y.diag); Y.G[...] = 0
    S = Solver(Y, lambda *x: None); at('set-up'); at0 = time.process_time(); _, _, H = block_cg(Sys(S), Y.F, Y.G, limit=12, keep=False); hit = None
loop = time.process_time() - at0; at('end')
o = dict(case=a.case, form=a.form, L=L, leaves=nl, set=a.set, live=a.live, hold=a.hold, tag=a.tag, base=base, kept=mark['set-up'][0], setup_peak=mark['set-up'][1], peak=mark['end'][1], whole=mark['end'][1] + base, setup_s=mark['set-up'][2], loop_s=loop, stop=hit, ran=len(H) - 1)
json.dump(o, open('%s/mem_%s_%s_%s%d%s.json' % (a.out, a.case.replace(':', '_'), a.form, 'live' if a.live else 'res', a.set, a.tag), 'w')); print(json.dumps(o), flush=True)
