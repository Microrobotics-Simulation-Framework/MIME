"""Truth for round bodies: the tetrahedral program of seat R7TR2 (solve.py, unchanged) on a tapered capsule in the room. usage: refr.py round-RATIO-r1-r2-L-tilt-al METHOD ORDER HOUT HSKIN"""
import sys, json, os, numpy as np, solve, shapes
from netgen.occ import *
from ngsolve import Mesh, Integrate, CF, x, y, z, dx, InnerProduct
name, meth, k, ho, hs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); r, r1, r2, L, t, al = map(float, name.split('-')[1:]); c = np.array([3.87, 3, 3.06])
H = (L + r1 + r2) / 2; x1 = -H + r1; x2 = x1 + L; e = np.array([np.cos(t), 0, -np.sin(t)]); f = np.array([np.sin(t), 0, np.cos(t)]); P = lambda X, q: gp_Pnt(*map(float, c + X * e + q * f)); sa = (r1 - r2) / L if L else 0.; ca = np.sqrt(1 - sa**2)
if name[:4] == 'ring': g_ = P(0, r1); b = Wire([Circle(Pnt(*map(float, c + r1 * e)), gp_Dir(0, 1, 0), r2)]); b = Face(b).Revolve(Axis(tuple(c), gp_Dir(*map(float, f))), 360)
elif L:
    am = (-np.pi / 2 + np.arcsin(sa)) / 2; bm = (np.pi / 2 + np.arcsin(sa)) / 2; A = lambda X, R, th: P(X + R * np.sin(th), R * np.cos(th)); a0 = np.arcsin(sa)
    w = Wire([ArcOfCircle(P(x1 - r1, 0), A(x1, r1, am), A(x1, r1, a0)), Segment(A(x1, r1, a0), A(x2, r2, a0)), ArcOfCircle(A(x2, r2, a0), A(x2, r2, bm), P(x2 + r2, 0)), Segment(P(x2 + r2, 0), P(x1 - r1, 0))]); b = Face(w).Revolve(Axis(tuple(c), gp_Dir(*map(float, e))), 360)
else: b = Sphere(tuple(c), r1)
b = b * Box((0, 0, 0), (8, 3, 6)); b.faces.name = 'skin'; b.faces.Max(Y).name = 'mid'; b.mat('body'); b.maxh = hs; b.faces.maxh = hs
R0, r0 = (float(q) for q in os.environ.get('CORE', '0,0').split(','))
if R0: g = Sphere(tuple(c), R0) * Box((0, 0, 0), (8, 3, 6)); g.faces.name = 'skin'; g.faces.Max(Y).name = 'mid'; g.mat('core'); g.maxh = hs; g.faces.maxh = hs; b = b - g; b.mat('body')
w = Box((0, 0, 0), (8, 3, 6)); w.faces.name = 'wall'; w.faces.Max(Y).name = 'mid'; w = w - b
if R0: w = w - g
w.mat('water')
for q in w.faces:
    if abs(q.center.y - 3) < 1e-9: q.name = 'mid'
m = Mesh(OCCGeometry(Glue([w, b] + ([g] if R0 else []))).GenerateMesh(maxh=ho, grading=float(os.environ.get('GRADE', '.35')), **solve.layers(True))); m.Curve(k + 1); V = 2 * float(Integrate(CF(1) * dx(definedon=m.Materials('body|core')), m)); q1, q2 = r1 * ca, r2 * ca; cap = lambda R, h: np.pi * h * h * (3 * R - h) / 3
Ve = np.pi / 3 * (L + (r2 - r1) * sa) * (q1 * q1 + q1 * q2 + q2 * q2) + cap(r1, r1 + r1 * sa) + cap(r2, r2 - r2 * sa) if L else 2 * np.pi**2 * r1 * r2**2 if name[:4] == 'ring' else 4 / 3 * np.pi * r1**3
o = np.zeros(3); I = np.eye(3); T = dict(push_x=(I[0], 0), push_y=(I[1], 0), push_z=(I[2], 0), spin_y=(o, shapes.SPIN_Y), shear_xz=(o, shapes.SHEAR_XZ), stretch_z=(o, shapes.STRETCH), spin_z=(o, shapes.SPIN_Z), shear_xy=(o, shapes.SHEAR_XY)); X = CF((x, y, z)) - CF(tuple(c))
lo = {g: solve.load_cf(m, [(['body', 'core'] if R0 else ['body'], F, M if not np.isscalar(M) else shapes.Z3, c, Ve)]) for g, (F, M) in T.items()}
if L: u = X[0] * float(e[0]) + X[2] * float(e[2]); s = m.MaterialCF({'body': 1.}, default=0) * (u * u - L * L / 12) * 12 / L**2 / Ve; lo['bend'] = CF((s * float(f[0]), 0, s * float(f[2])))
if R0:
    for g_ in ('push_x', 'push_z', 'spin_y', 'stretch_z'): F, M = T[g_]; lo['core_' + g_] = solve.load_cf(m, [(['core'], F, M if not np.isscalar(M) else shapes.Z3, c, 4 / 3 * np.pi * R0**3)])
ev = {'core_' + q for q in shapes.EVEN} | shapes.EVEN | {'bend'}; C, K, D, info = solve.run(m, [('water', 1.), ('body', solve.RIGID if r >= 1e6 else r)] + ([('core', r0)] if R0 else []), lo, al, [([g for g in lo if g in ev], True), ([g for g in lo if g not in ev], False)], meth, k)
tag = f'{name}_{meth}{k}_{ho:g}_{hs:g}' + ('_core' if R0 else ''); os.makedirs('out', exist_ok=True); np.savez(f'out/{tag}.npz', C=C, names=list(lo), info=json.dumps(info)); print(tag, 'ne', m.ne, 'gb', info['gb'], 'bal %.0e' % info['balance'], 'vol/exact-1 %.1e' % (V / Ve - 1), ' '.join(f'{g}={C[i, i]:.6g}' for i, g in enumerate(lo)), flush=True)
