"""One switch at a time in a copy of the pass loop held in memory.  python sw.py OUT.json sw=NAME key=value"""
import sys, types
a = sys.argv[1:]; sw = [q[3:] for q in a if q.startswith('sw=')]; a = [q for q in a if not q.startswith('sw=')]; src = open('con.py').read()
def rep(o, n):
    global src
    assert src.count(o) >= 1, o; src = src.replace(o, n)
for s in sw:
    if s == 'start': rep('p.film(xm, w.mu, w.x)', 'p.film(w.x, w.mu, w.x)')                      # film on the shape at the start of the step
    elif s == 'end': rep('p.film(xm, w.mu, w.x)', 'p.film(x1, w.mu, w.x)')                     # ... at the end
    elif s == 'noslip': rep('np.sqrt(mu * ell / h)', '0 * np.sqrt(mu * ell / h)')              # shear of the film off
    elif s.startswith('g'): rep('w.g = 1 / 16', 'w.g = %s' % s[1:])                            # share of the last change (more damping)
    elif s == 'nofeet': rep('if not fine(Vn)', 'if not fine(Vn, .3)')
    elif s == 'mu9': rep('p.film(xm, w.mu, w.x)', 'p.film(xm, .9 * w.mu, w.x)')                 # planted fault: a film 10 % too thin
    elif s == 'guard': rep('i0 - a < n // 2', 'b - a < n - 2'); rep('b - i0 < n // 2', 'b - a < n - 2')      # the film's window: ends by place, not by half the count of lines
    elif s == 'none': pass
    else: raise SystemExit('unknown switch ' + s)
m = types.ModuleType('con'); m.__file__ = 'con.py'; sys.modules['con'] = m; exec(compile(src, 'con.py', 'exec'), m.__dict__)
import run6
run6.main(a[0], run6.args(a[1:]))
