"""python truth.py SCENE [axes y] [shell]: fitted bricks at several sizes, chosen by the number of unknowns alone; files out/T_SCENE_i.npz"""
import sys, os, time, numpy as np, softfe as F, scene3 as sc
name, axes, kind = sys.argv[1], (sys.argv + ['y'])[2], (sys.argv + ['', ''])[3]; S = sc.get(name); al = S['al']; os.makedirs('out', exist_ok=True); cls = F.Shell if kind == 'shell' else F.Tensor
if kind == 'low':                                  # tilted body close to the floor: the lower right edge goes straight down, the right face fans out over the floor, then up the wall
    src = open(F.__file__).read(); a = src.index('class Shell:'); src = src[a:src.index('\nclass FE:')]; assert src.count('O = room / 2 * (1 + C)') == 1
    def OUT(C, b, room):
        xc = float(sc.place(b, np.array([b['half'][0], 0, -b['half'][2]]))[0]); z = C[:, 2]; R = np.where((z < 0)[:, None], np.stack([xc + (room[0] - xc) * (z + 1), 0 * z], 1), np.stack([0 * z + room[0], room[2] * z], 1)); L = np.stack([0 * z, room[2] / 2 * (1 + z)], 1); P = L + ((C[:, 0] + 1) / 2)[:, None] * (R - L); return np.stack([P[:, 0], room[1] / 2 * (1 + C[:, 1]), P[:, 1]], 1)
    F.OUT = OUT; exec(src.replace('O = room / 2 * (1 + C)', 'O = OUT(C, b, room)'), F.__dict__); cls = F.Shell
class Turn(F.Tensor):                              # level bricks turned with the body inside a ball, by less and less towards its rim: shells turn on themselves, no volume changes
    def map(s, X):
        b = s.S['bodies'][0]; Q = np.array(b['Q']); c = np.array(b['c']); h = np.array(b['half']); t = np.arccos((np.trace(Q) - 1) / 2); a = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]]) / (2 * np.sin(t)); q = X - c; r = np.sqrt((q * q).sum(1)); r1 = np.linalg.norm(h) * 1.02; r2 = .985 * min(c.min(), (np.array(s.S['room']) - c).min()); y = np.clip((r - r1) / (r2 - r1), 0, 1); f = t * (1 - y * y * (3 - 2 * y)); C, D = np.cos(f)[:, None], np.sin(f)[:, None]
        return c + q * C + np.cross(a, q) * D + a * (q @ a)[:, None] * (1 - C)
if kind == 'turn': cls = Turn
def level(p, target):
    lo, hi = .2, 4.
    for _ in range(9):
        m = (lo + hi) / 2; M = cls(sc.get(name), m, p, axes.strip('-')); lo, hi = (m, hi) if 3 * len(M.X) < target else (lo, m)
    return lo
P = [(2, 180e3), (2, 420e3), (3, 280e3)] if al < 1000 else [(3, 150e3), (3, 380e3)]
if kind and al >= 1000: P = [(3, 150e3), (3, 330e3)]
if len(sys.argv) > 4: P = [(int(q.split(':')[0]), float(q.split(':')[1])) for q in sys.argv[4].split(',')]
for i, (p, t) in enumerate(P):
    if al >= 1000 and issubclass(cls, F.Tensor): F.MESH.update(first=2.2, slope=2.)
    l = level(p, t)
    if al >= 1000 and issubclass(cls, F.Tensor) and i: F.MESH.update(first=1.2, slope=.9); l = level(p, t)
    M = cls(S, l, p, axes.strip('-')); print(name, i, 'degree', p, 'level %.2f' % l, flush=True); R = F.run(M); np.savez('out/T_%s_%d.npz' % (name + (os.environ.get('SUF') or ''), i), p=p, level=l, room=R['info'][0, 0], **R); print('C', *('%.6g' % v for v in np.diag(R['C'])), flush=True)
