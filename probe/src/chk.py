"""first checks of the rig: plain against split, dropout at zero softness, 'all' preconditioner gives one step"""
import sys, time, numpy as np, fs
t = time.time(); g = fs.Rig(gap=None if sys.argv[1] == 'far' else float(sys.argv[1]), nbx=int(sys.argv[2]), nby=int(sys.argv[3]))
print('cells', g.nx, g.ny, 'nodes', g.N)
for e in (1., 1e-4, 1e-8, 0.):
    st = fs.Step(g, fs.eps_field(g, 'uni', e)); o = st.solve_split(); v = st.vel(o)
    line = [f'eps {e:g} unknowns b {st.nbd} fluid {st.nfd} p {st.npr}', 'max|b| %.3e' % abs(o['b']).max(), 'q', o['q']]
    if e > 0: p = st.plain(); line += ['plain-split v %.2e' % fs.rel(p['v'], v), 'sig %.2e' % fs.rel(p['sig'], o['sig'])]
    if e in (1., 1e-4): line += ['steps', [st.outer(k, a)[0] for k, a in (('solid', 0), ('patch', 0.), ('patch', .3), ('mass', 0), ('diag', 0), ('all', 0))]]
    print(*line, flush=True)
print('sec', time.time() - t)
