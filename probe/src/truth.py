"""Truth for spec.py's scenes: the tetrahedral program solve.py (seat r7tr2) with one more kind of load, work on slopes.   python truth.py SCENE HOUT HSKIN [order=3]   (env LAY: flat cells at the skin)
A blob is a ball's mesh moved by a smooth shift that dies away before the walls; a helix is a disc drawn along the wound line, with ball ends."""
import sys, json, os, numpy as np, inspect, spec
import ngsolve as ng
from ngsolve import *
from netgen.occ import *
import solve
src = inspect.getsource(solve.run); old = 'f += loads[g] * v * dx(bonus_intorder=1)'; assert src.count(old) == 1; new = "f += (loads[g][0] * v + InnerProduct(loads[g][1], Grad(v))) * dx(bonus_intorder=1)"; exec(compile(src.replace(old, new), 'run', 'exec'), solve.__dict__)   # the one line changed
name, ho, hs = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); k = int(sys.argv[4]) if len(sys.argv) > 4 else 3; s = spec.get(name); c = np.array(s['c'], float); Q = spec.axes(s); e, f = Q[:, 0], Q[:, 2]; K = s['kind']; full = K == 'helix'; H = Box((0, 0, 0), (8, 6 if full else 3, 6)); P = lambda X, q: gp_Pnt(*map(float, c + X * e + q * f)); ax = Axis(tuple(c), gp_Dir(*map(float, e)))
def capsule(r1, r2, L):
    if not L: return Sphere(tuple(c), r1)
    x1, x2 = -(L + r1 + r2) / 2 + r1, (L + r1 + r2) / 2 - r2; a0 = np.arcsin((r1 - r2) / L); am, bm = (a0 - np.pi / 2) / 2, (a0 + np.pi / 2) / 2; A = lambda X, R, th: P(X + R * np.sin(th), R * np.cos(th))
    return Face(Wire([ArcOfCircle(P(x1 - r1, 0), A(x1, r1, am), A(x1, r1, a0)), Segment(A(x1, r1, a0), A(x2, r2, a0)), ArcOfCircle(A(x2, r2, a0), A(x2, r2, bm), P(x2 + r2, 0)), Segment(P(x2 + r2, 0), P(x1 - r1, 0))])).Revolve(ax, 360)
if K == 'round': b = capsule(s['r1'], s['r2'], s['L'])
elif K == 'ring': b = Face(Wire([Circle(Pnt(*map(float, c + s['R0'] * e)), gp_Dir(0, 1, 0), s['r'])])).Revolve(Axis(tuple(c), gp_Dir(*map(float, f))), 360)
elif K == 'block': h = s['half']; b = Box(tuple(c - h), tuple(c + h)).Rotate(Axis(tuple(c), gp_Dir(0, 1, 0)), np.degrees(s['tilt']))
elif K == 'blob': b = Sphere(tuple(c), s['R'])
else:
    S_, a_, g = np.pi * s['turns'], s['a'], s['p'] / (2 * np.pi); x0 = c - np.array([g * S_, 0, 0]); cyl = Cylinder(tuple(x0), gp_Dir(1, 0, 0), r=a_, h=2 * g * S_).faces[0]; w_ = Edge(Segment((0, 0), (2 * S_, 2 * g * S_)), cyl); p0, p1, t0 = w_.start, w_.end, w_.start_tangent; b = Pipe(Wire([w_]), Face(Wire([Circle(p0, gp_Dir(t0.x, t0.y, t0.z), s['r'])]))); b = b + Sphere(p0, s['r']) + Sphere(p1, s['r']); b = b.Rotate(Axis(tuple(c), gp_Dir(1, 0, 0)), -90)
b = b * H; b.faces.name = 'skin'
if not full: b.faces.Max(Y).name = 'mid'
b.mat('body'); b.maxh = hs; b.faces.maxh = hs; g_ = None; co = s.get('core')
if K == 'block':
    for q in b.edges: q.maxh = float(os.environ.get('HEDGE', '.05')) if abs(q.start.y - 3) + abs(q.end.y - 3) > 1e-9 else hs
if co:
    if 'cut' in co: g_ = b * HalfSpace(P(co['cut'], 0), gp_Vec(*map(float, e)))
    else: g_ = (Sphere(tuple(c), co['ball']) if 'ball' in co else capsule(co['rod'], co['rod'], s['L'])) * H
    b = b - g_
    for q, m_ in ((b, 'body'), (g_, 'core')): q.mat(m_); q.maxh = hs; q.faces.maxh = hs
w = Box((0, 0, 0), (8, 6 if full else 3, 6)); w.faces.name = 'wall'
if not full: w.faces.Max(Y).name = 'mid'
w = w - b
if co: w = w - g_
w.mat('water')
if not full:
    for o in [w, b] + ([g_] if co else []):
        for q in o.faces:
            if abs(q.center.y - 3) < 1e-9: q.name = 'mid'
m = Mesh(OCCGeometry(Glue([w, b] + ([g_] if co else []))).GenerateMesh(maxh=ho, grading=float(os.environ.get('GRADE', '.35')), **({'curvaturesafety': float(os.environ['CS']), 'closeedgefac': None} if 'CS' in os.environ else {}), **solve.layers(not full))); m.Curve(k + 1); X = CF((x, y, z)) - CF(tuple(c))
if K == 'blob':
    R = s['R']; Y = CF(tuple(sum(float(Q[i, j]) * X[i] for i in range(3)) for j in range(3))); A, T = np.array(s['A']), np.array(s['T']); r2 = X * X + 1e-30; r = sqrt(r2); a2 = sum(float(A[i, j]) * Y[i] * Y[j] for i in range(3) for j in range(3) if A[i, j]); a3 = sum([float(T[i, j, l]) * Y[i] * Y[j] * Y[l] for i in range(3) for j in range(3) for l in range(3) if T[i, j, l]], CF(0.)); t = (r - R) / (2.6 - R); fade = IfPos(1 - t, (1 - t)**4 * (1 + 4 * t), 0)
    D = GridFunction(VectorH1(m, order=k + 1)); D.Set(X * m.MaterialCF({'body': a2 / R**2 + a3 / R**3, 'water': (a2 / r2 + a3 / (r2 * r)) * fade}), bonus_intorder=6); m.SetDeformation(D)
fac = 1 if full else 2; vol = {q: fac * float(Integrate(CF(1) * dx(definedon=m.Materials(q)), m)) for q in m.GetMaterials()}; pats = [('water', 1.), ('body', s['ratio'])] + ([('core', co['ratio'])] if co else [])
def cf(v): v = np.asarray(v, float); return CF(tuple(v.ravel().tolist()), dims=v.shape)
L = {}
for n, l in spec.loads(s).items():
    on = {'body': 1., 'core': 1.} if l['part'] == 'all' else {'core': 1.}; on = m.MaterialCF({q: v for q, v in on.items() if q in vol}, default=0.); F = cf(l.get('f0', np.zeros(3))) + cf(l.get('A', np.zeros((3, 3)))) * X
    if 'sq' in l: a, q0, d, u = l['sq']; q = X * cf(u); F = F + (a * q * q - q0) * cf(d)
    S = cf(l.get('S0', np.zeros((3, 3)))) + (X * cf(l['a']) * cf(l['S1']) if 'S1' in l else cf(np.zeros((3, 3)))); L[n] = (on * F, on * S)
sides = [(list(L), None)] if full else [([n for n in L if n.replace('core_', '') not in spec.ODD and n not in spec.ODD], True), ([n for n in L if n in spec.ODD], False)]
C, K_, Ds, info = solve.run(m, pats, L, s['al'], sides, 'th', k); Ve = spec.volume(s); info.update(ho=ho, hs=hs, vol=[(vol['body'] + vol.get('core', 0)) / Ve - 1] + ([vol['core'] / spec.corevolume(s) - 1] if co else [])); lay = os.environ.get('LAY', ''); tag = f'{name}_{ho:g}_{hs:g}{"_L" + lay.replace(",", "+") if lay else ""}{"I" if os.environ.get("LAYIN") else ""}'; os.makedirs('out', exist_ok=True); np.savez('out/%s.npz' % tag, C=C, names=list(L), info=json.dumps(info)); print(tag, 'ne', info['ne'], 'gb', info['gb'], 'bal %.0e' % info['balance'], 'vol off', np.array(info['vol']).round(7), ' '.join(f'{g}={C[i, i]:.6g}' for i, g in enumerate(L)), flush=True)
