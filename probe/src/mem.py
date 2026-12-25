"""mem.py: what a process holds. Machine side: resident bytes and their peak since the last mark (kernel counters). Live side: tracemalloc's current and peak bytes, and a walk over every reachable array and python object, by owner."""
import sys, gc, ctypes, tracemalloc, numpy as np
def status():
    d = {}
    for t in open('/proc/self/status'):
        if t[:6] in ('VmRSS:', 'VmHWM:'): d[t[2:5]] = int(t.split()[1]) * 1024
    return d
def reset():
    try: open('/proc/self/clear_refs', 'w').write('5')
    except OSError: pass
def settle(n=1 << 18):
    """every block over n bytes gets pages of its own and gives them back when freed (glibc's mallopt)"""
    try: c = ctypes.CDLL('libc.so.6'); return [c.mallopt(-3, n), c.mallopt(-1, n)]
    except OSError: return None
def trim():
    gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass
class Meter:
    """mark(name): peak since the last mark, bytes now. walk at the marks whose name holds one of the given words"""
    def __init__(s, trace=False, walk=(), roots=None): s.trace = trace; s.words = walk; s.rows = []; s.walks = {}; s.roots = roots or (lambda: {}); s.on = True; s.hi = 0
    def before(s):
        if tracemalloc.is_tracing(): s.hi = max(s.hi, tracemalloc.get_traced_memory()[1])
    def after(s):
        if tracemalloc.is_tracing(): tracemalloc.reset_peak()
    def base(s):
        trim(); s.py0 = pyobjects() if s.words else 0; s.b0 = status()['RSS']
        if s.trace: tracemalloc.start(1); tracemalloc.reset_peak()
        reset()
    def mark(s, name):
        if not s.on: return
        m = status(); r = dict(name=name, rss=m['RSS'] - s.b0, peak=m['HWM'] - s.b0)
        if s.trace: r['live'], hi = tracemalloc.get_traced_memory(); r['live_peak'] = max(hi, s.hi); s.hi = 0
        s.rows.append(r)
        if any(w in name for w in s.words) and name not in s.walks:
            if s.trace: tracemalloc.stop()
            s.walks[name] = walk(s.roots(), s.py0)
        if s.trace and tracemalloc.is_tracing(): tracemalloc.reset_peak()
        reset()
def pyobjects():
    t = 0; seen = set()
    for o in gc.get_objects():
        for x in [o] + [r for r in gc.get_referents(o) if not gc.is_tracked(r)]:
            if id(x) in seen or isinstance(x, np.ndarray): continue
            seen.add(id(x))
            try: t += sys.getsizeof(x)
            except Exception: pass
    return t
def whole(a):
    while isinstance(a.base, np.ndarray): a = a.base
    return a
def walk(roots, py0):
    """bytes of the arrays by owner: named roots first (each attribute by itself), then the variables of the running functions, then whatever is left"""
    seen = set(); by = {}
    def go(o, label, dep):
        if isinstance(o, np.ndarray):
            o = whole(o)
            if id(o) not in seen: seen.add(id(o)); by[label] = by.get(label, 0) + o.nbytes
            if o.dtype != object: return
        if id(o) in seen or dep > 8 or isinstance(o, (str, bytes, int, float, type)) or callable(o) and not hasattr(o, '__dict__') or type(o).__name__ in ('module', 'function', 'frame'): return
        seen.add(id(o)); d = getattr(o, '__dict__', None)
        for x in (list(o.values()) if isinstance(o, dict) else o if isinstance(o, (list, tuple, set)) else list(d.values()) if d else ()): go(x, label, dep + 1)
    hold = {id(o) for o in roots.values()}
    for n, o in roots.items():
        for k, v in list(vars(o).items()):
            if id(v) in hold: continue
            if k == 'lev':
                for q in v: seen.add(id(q)); [go(x, n + '.lev.' + k_, 0) for k_, x in list(vars(q).items())]
            else: go(v, n + '.' + k, 0)
    seen |= hold; f = sys._getframe(1)
    while f: [go(v, f.f_code.co_name + ':' + k, 0) for k, v in list(f.f_locals.items()) if k not in ('roots', 'seen', 'by')]; f = f.f_back
    rest = 0
    for o in gc.get_objects():
        for x in gc.get_referents(o):
            if isinstance(x, np.ndarray):
                x = whole(x)
                if id(x) not in seen: seen.add(id(x)); rest += x.nbytes
    by['(other arrays)'] = rest; return dict(arrays=by, total=sum(by.values()), python=pyobjects() - py0)
