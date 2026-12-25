"""a disc in a closed box, both moved over the lattice; every step's force.
python mv.py OUT.json case=slide|press rule=on|off|code w=1 off=0.005 dt=.001 T=.02 g=.01 V=1 turn=0 rho=1"""
import sys, os, json, time
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np, cases25 as C, model as M, geo as G, motion, space as Sp
import soft
A = dict(case='slide', rule='on', w=1., off=.005, dt=.001, T=.02, g=.01, V=1., x=.21, turn=0., rho=1., direct=0, kt=1, pc=0, qk=-1, ng=8, n=0, bx=18., by=24., dry=0, arm='N0', zero=0)
out = sys.argv[1]
for a in sys.argv[2:]: k, v = a.split('='); assert k in A, k; A[k] = type(A[k])(v)
CELLS = M.Scene.cells; LOG = []
def cells(s, body=None, box=None, ext=None):
    if A['rule'] != 'code':
        e = np.array([G.ends(p) for q, _ in (box or s.box) for p in q]); n = 1 if A['rule'] == 'on' else 0; ext = np.minimum(e[:, :2], e[:, 2:]).min(0) - n, np.maximum(e[:, :2], e[:, 2:]).max(0) + n
    c = CELLS(s, body, box, ext); LOG.append([int(sum(map(len, c))), int(len(c[0]))]); return c
M.Scene.cells = cells; Sp.PIECE = A['pc']; motion.DRYSIDE = A['dry']; w, V, g, R = A['w'], A['V'], A['g'], 6.
gap = (lambda t: g) if A['case'] == 'slide' else lambda t: g - V * t
vel = (V, w) if A['case'] == 'slide' else (0., w - V)
pose = lambda t: (np.array([V * t if A['case'] == 'slide' else 0., R + gap(t) + w * t]), 0., np.array(vel), 0.)
c = dict(letter='M', eq='ns', rho=A['rho'], box=C.box(-A['bx'], A['bx'], 0, A['by'], velocity=(0., w)), box_moves=True, drift=(0., w), bodies=[C.rigid(C.disc((0, R + g), R))], pose=pose, dt=A['dt'], T=A['T'], motions={'-': {}})
steps = A['n'] or round(A['T'] / A['dt']); t0 = time.time(); ROW = []; _imp = motion.implicit
def implicit(o, *a, **k):
    z = _imp(o, *a, **k); B, m = z[2]['B'], z[2]['m']; q, inv, _, nr = o.r; Ar = np.bincount(inv, o.W[q], nr); v = B @ z[0]; ROW.append([z[2]['n'], int(nr), float(abs((v - a[7])[0::3]).max()), float(Ar.min()), int(o.t.K), len(o.W)]); return z
motion.implicit = implicit; rec = dict(A=A)
try:
    r = motion.run(c, (A['x'], A['off'], A['turn']), dt=A['dt'], steps=steps, arm=A['arm'], zero=A['zero'], rho=6.4, K_max=14, transport=A['kt'], direct=A['direct'], ng=A['ng'])[0]; t = [A['dt'] * (n + 1) for n in range(steps)]
    a = [float(np.arccosh(1 + gap(z) / R)) for z in t]; ex = [4 * np.pi / (z - np.tanh(z)) * V for z in a] if A['case'] == 'press' else [4 * np.pi / z * V for z in a]
    rec.update(t=t, line=[A['off'] - w * z for z in t], gap=[gap(z) for z in t], F=r['F'], Tq=r['T'], E=r['E'], ex=ex, ok=r['stop_reached'], iters=r['iters'], least=r['least_pivot'], tres=r['transport_residual'], peak=r['peak_GB'], diag=r['diag'], row=ROW[-steps:], laid=LOG)
except Exception as e:
    import traceback; rec.update(error=repr(e)[:300], tb=traceback.format_exc()[-900:], row=ROW, laid=LOG)
rec['wall'] = round(time.time() - t0, 1); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(rec, open(out, 'w')); print(out, rec.get('error', ''), rec.get('ok'), rec['wall'], rec.get('peak'), [round(f[1] / e - 1, 5) for f, e in zip(rec.get('F', []), rec.get('ex', []))][:6], [round(f[0], 2) for f in rec.get('F', [])][:6], rec.get('ex', [])[:2], flush=True); sys.exit(1 if 'error' in rec else 0)
