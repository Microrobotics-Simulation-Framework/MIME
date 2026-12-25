"""events at rest: force at offsets +-s about an exact event; step and slope jump.  args: kind seed0 seed1 N"""
import sys, json, numpy as np
from bx import *
N = 8
forms = ('none', 'own1', 'two', 'twoP', 'twov', 'twovP', 'cell')
def inside(V, N):
    """the weight's band stays off the box wall"""
    L = Body(V).lines(0, 0); t = np.linspace(0, N, 161); z = 0 * t; o = z + N
    x = np.vstack([np.column_stack(q) for q in ((t, z), (t, o), (z, t), (o, t))])
    return ((x @ L[:, :2].T + L[:, 2]).max(1) > 1.01).all()
def covered(V):
    L = Body(V).lines(0, 0)
    for i in range(N):
        for j in range(N):
            x = UNIT + [i, j]; q = (x @ L[:, :2].T + L[:, 2]).max(1)
            if q.max() < 1e-12 and q.max() > -1e-12 and (abs(q) < 1e-12).sum() == 1: return True
    return False
def case(kind, seed):
    for t in range(200):
        V, d = case_(kind, seed + 100000 * t)
        if inside(V, N) and (kind != 'birth' or covered(V)): return V, d
    raise SystemExit('no pose')
def case_(kind, seed):
    """base polygon (event exactly at shift 0), direction"""
    r = np.random.default_rng(1000 + seed); c = N / 2
    if kind in ('aligned', 'double'):
        a, b = r.uniform(2.1, 3.3, 2); x = c + r.uniform(-.5, .5)
        if kind == 'double': a, b, x = 3., 2., float(int(c)) + .5
        side = r.integers(3)
        if side == 0 or kind == 'double': V = rect(x, 0, a, b)                          # rectangle, top on the line
        elif side == 1: V = np.array([[x - a / 2, 0], [x + a / 2, 0], [x + r.uniform(-.6, .6), b]])   # triangle, bottom on the line
        else: V = np.array([[x - a / 2, 0], [x + a / 2, 0], [x + a * r.uniform(.2, .4), b], [x - a * r.uniform(.2, .4), b]])
        V = V.copy(); y0 = V[:, 1].max() if side == 0 or kind == 'double' else 0.
        V[:, 1] -= y0
        if side == 0 or kind == 'double': V[2:, 1] = 0.; V[:, 1] += int(c) + 1; d = [r.uniform(-.8, .8), 1.]
        else: V[:, 1] += int(c) - 1; d = [r.uniform(-.8, .8), 1.]
        if r.random() < .5: V = V[:, ::-1][::-1]; d = d[::-1]
        if kind == 'double': d = [1., 1.]
        return V, np.array(d)
    m = r.integers(3, 7); R = r.uniform(1.3, 1.75) * (1.35 if m == 3 else 1.); th = r.uniform(0, 7)
    V = ngon(0, 0, R, m, th); P = np.array([int(c) + r.integers(0, 2), int(c) + r.integers(0, 2)], float)
    k = r.integers(m)
    if kind == 'birth': z = r.uniform(.25, .75); q = V[k] + z * (V[(k + 1) % m] - V[k])       # an edge through a lattice point
    else:                                                                                     # a corner on a lattice line
        q = V[k]; P = P + (np.array([r.uniform(.1, .9), 0]) if r.random() < .5 else np.array([0, r.uniform(.1, .9)]))
    V = V - q + P; V = np.asarray(V, np.longdouble)
    if kind != 'birth': V[k] = P
    t = r.uniform(0, 7); return V, np.array([np.cos(t), np.sin(t)])
def F(V, sh, form, k=1):
    m = Model(N * k, [Body(np.asarray(V, np.longdouble) * k, sh)], form=form); f = m.solve(np.array([1., .4])); return float(f @ [1., .4]), m
if __name__ == '__main__':
    kind, a0, a1, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if len(sys.argv) > 5: forms = tuple(sys.argv[5].split(','))
    out = open('ev_%s_%d_%d.jsonl' % (kind, a0, k), 'w')
    for seed in range(a0, a1):
        V, d = case(kind, seed); d = d / np.linalg.norm(d); rec = dict(kind=kind, seed=seed, k=k)
        nw = [len(F(V, d * s, 'none', k)[1].leaf) for s in (-1e-7, 1e-7)]; rec['leaf'] = nw
        for form in forms:
            S = [1e-3, 5e-4, 1e-6, 1e-8]; fp = []; fm = []; res = 0
            for s in S:
                f, m = F(V, d * s, form, k); fp.append(f); res = max(res, m.res); f, m = F(V, -d * s, form, k); fm.append(f); res = max(res, m.res)
            F0 = abs(fp[0]); sp = (fp[1] - fp[3]) / 5e-4; sm = (fm[3] - fm[1]) / 5e-4
            sp2 = (fp[0] - fp[3]) / 1e-3; sm2 = (fm[3] - fm[0]) / 1e-3
            # remove the smooth change over 2 s
            st = [abs(fp[q] - fm[q] - (sp + sm) * S[q]) / F0 for q in (2, 3)]
            rec[form] = dict(step6=st[0], step8=st[1], slope=abs(2 * (sp - sm) - (sp2 - sm2)) / F0, slopen=(2 * (sp - sm) - (sp2 - sm2)) / F0, res=res, ndof=m.ndof, F=F0)
        out.write(json.dumps(rec) + '\n'); out.flush()
