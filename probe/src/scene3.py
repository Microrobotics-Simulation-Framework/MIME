"""Scenes: soft and rigid bodies in a closed water room, one step from still water. Free of any mesh.
Unknown: speed u, div u = 0, 0 on the room's walls. al u - div(2 n D(u)) + grad p = f, n = 1 in water, n = ratio in a soft body (modulus x step / viscosity), rigid motion in a body of ratio 'rigid'; al = density/step, the same in water and bodies.
A load is a list of parts: force per volume f = f0 + A (x - c) (room axes, c given) on a box of the body, given in the body's own coordinates q. Reading C[i, j] = work of load i on the answer to load j.
Body coordinates -> room: 'box': x = c + Q q. 'bent' (radius Rad, axis along y, ends up): x = c + ((Rad - q3) sin(q1/Rad), q2, Rad - (Rad - q3) cos(q1/Rad))."""
import numpy as np
ROOM = np.array([8., 6., 6.])


def place(b, q):
    q = np.asarray(q, float); c = np.array(b['c'])
    if b['kind'] == 'box': return c + q @ np.array(b['Q']).T
    R = b['Rad']; h = q[..., 0] / R; r = R - q[..., 2]; return c + np.stack([r * np.sin(h), q[..., 1], R - r * np.cos(h)], -1)


def rule(s, part, n=8):
    """own points and weights (volume) on a load's box; no mesh needed"""
    b = body(s, part['on']); lo, hi = map(np.array, part['box']); x, w = np.polynomial.legendre.leggauss(n); g = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); W = np.einsum('i,j,k->ijk', w, w, w).ravel() * np.prod(hi - lo) / 8; q = lo + (g + 1) / 2 * (hi - lo)
    return place(b, q), W * (1 - q[:, 2] / b['Rad'] if b['kind'] == 'bent' else 1)


def body(s, name): return next(b for b in s['bodies'] if b['name'] == name)
def force(part, x): return np.array(part['f0']) + (x - np.array(part['c'])) @ np.array(part['A']).T
def roty(t): c, s = np.cos(t), np.sin(t); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]
def box(name, ratio, c, half, Q=None): return dict(name=name, kind='box', ratio=ratio, c=list(map(float, c)), half=list(map(float, half)), Q=Q or np.eye(3).tolist())


def part(b, f0=(0, 0, 0), A=None, lo=None, hi=None):
    h = np.array(b['half']); lo = -h if lo is None else np.where(np.isnan(lo), -h, lo); hi = h if hi is None else np.where(np.isnan(hi), h, hi); v = np.prod(hi - lo); return dict(on=b['name'], box=[lo.tolist(), hi.tolist()], f0=(np.array(f0, float) / v).tolist(), A=((np.zeros((3, 3)) if A is None else np.array(A, float)) / v).tolist(), c=b['c'])


N = np.nan
AS = dict(spin_y=((0, 0, 1), (0, 0, 0), (-1, 0, 0)), shear_xz=((0, 0, 1), (0, 0, 0), (1, 0, 0)), stretch_z=((-1, 0, 0), (0, -1, 0), (0, 0, 2)), spin_z=((0, -1, 0), (1, 0, 0), (0, 0, 0)), shear_xy=((0, 1, 0), (1, 0, 0), (0, 0, 0)))


def block_loads(b):
    L = {'push_x': [part(b, (1, 0, 0))], 'push_y': [part(b, (0, 1, 0))], 'push_z': [part(b, (0, 0, 1))]}
    for k, A in AS.items(): L[k] = [part(b, A=A)]
    L['corner'] = [part(b, (1, 0, 0), lo=(0, N, 0))]; return L


def sheet_loads(b):
    e = b['half'][0] / 2; L = {'push_x': [part(b, (1, 0, 0))], 'push_y': [part(b, (0, 1, 0))], 'push_z': [part(b, (0, 0, 1))], 'spin_y': [part(b, A=AS['spin_y'])], 'spin_z': [part(b, A=AS['spin_z'])], 'shear_xy': [part(b, A=AS['shear_xy'])]}
    a, m, c = dict(hi=(-e, N, N)), dict(lo=(-e, N, N), hi=(e, N, N)), dict(lo=(e, N, N))
    L['bend'] = [part(b, (0, 0, .5), **a), part(b, (0, 0, -1), **m), part(b, (0, 0, .5), **c)]; L['pull'] = [part(b, (-1, 0, 0), **a), part(b, (1, 0, 0), **c)]
    y = ((0, 0, 0), (0, 0, 0), (0, 1, 0)); L['twist'] = [part(b, A=-np.array(y), **a), part(b, A=y, **c)]; return L


def fin(name, bodies, loads, al, opens=()): return dict(name=name, room=ROOM.tolist(), al=float(al), bodies=bodies, loads=loads, opens=list(opens))


def press(ratio, gap, al=0, c=(3.87, 3, 3.06), half=(1, .8, .6), plate=(1.45, 1.17, .2)):
    """block between two free rigid plates"""
    c, half, plate = map(np.array, (c, half, plate)); b = box('block', ratio, c, half); d = np.array([0, 0, half[2] + gap + plate[2]]); lo, hi = box('low', 'rigid', c - d, plate), box('high', 'rigid', c + d, plate); L = {'squeeze': [part(lo, (0, 0, 1)), part(hi, (0, 0, -1))], 'slide': [part(lo, (-1, 0, 0)), part(hi, (1, 0, 0))], **block_loads(b)}; z = c[2] - half[2]
    o = [dict(name='low_gap_x', corner=[c[0] + half[0], c[1] - half[1], z - gap], e1=[0, 2 * half[1], 0], e2=[0, 0, gap]), dict(name='high_gap_x', corner=[c[0] + half[0], c[1] - half[1], c[2] + half[2]], e1=[0, 2 * half[1], 0], e2=[0, 0, gap])]
    return fin(f'press-{ratio}-{gap}-{al}', [b, lo, hi], L, al, o)


def block(ratio, tilt=0., al=0, c=(3.87, 3, 3.06), half=(1, .8, .6)): b = box('block', ratio, c, half, roty(tilt)); return dict(fin(f'block-{ratio}-{tilt}-{al}', [b], block_loads(b), al), tilt=tilt)


def cant(ratio, al=0, c=(3.87, 3.11, 3.06), half=(1, .8, .6), angle=.35, axis=(1, 2, 3)):
    """block turned about a slanted axis, off the middle in all three directions (needs axes '-' and the second mesh)"""
    a = np.array(axis, float) / np.linalg.norm(axis); X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); b = box('block', ratio, c, half, (np.eye(3) + np.sin(angle) * X + (1 - np.cos(angle)) * X @ X).tolist()); return fin(f'cant-{ratio}-{al}', [b], block_loads(b), al)


def carried(al=0):
    """rigid box off the middle of the room, six rigid loads: checks against older rigid-body numbers (needs axes '-')"""
    b = box('block', 'rigid', (2.4, 3.07, 2.9), (1, .8, .6)); L = {k: v for k, v in block_loads(b).items() if k.split('_')[0] in ('push', 'spin')}; L['spin_x'] = [part(b, A=((0, 0, 0), (0, 0, -1), (0, 1, 0)))]; return fin('carried', [b], L, al)


def sheet(ratio, t=.1, Rad=0., gap=None, al=0, c=(3.87, 3, 3.06), half=(2, 1.5)):
    """Rad 0: flat. gap: between the sheet's lowest place and the floor z = 0"""
    c = [c[0], c[1], c[2] if gap is None else gap + t / 2]; b = box('sheet', ratio, c, (*half, t / 2)); o = []
    if Rad: b.update(kind='bent', Rad=float(Rad)); b.pop('Q')
    if gap is not None:
        e = place(b, (half[0], -half[1], -t / 2)); f = np.array([c[0] + half[0], e[1], 0]); o = [dict(name='under_end_x', corner=f.tolist(), e1=[0, 2 * half[1], 0], e2=(e - f).tolist())]
    return fin(f'sheet-{ratio}-{t}-{Rad}-{gap}-{al}', [b], sheet_loads(b), al, o)


def frame(ratio, al=0, c=(3.87, 3, 3.06), half=(1, 1, .25), hole=.25):
    """square ring lying flat: square hole of width 2 x hole, its opening read at the lower face; four boxes, one body"""
    c = np.array(c); h, z = half[0], half[2]; w = (h - hole) / 2; m = (h + hole) / 2; b = [box('east', ratio, c + (m, 0, 0), (w, half[1], z)), box('west', ratio, c - (m, 0, 0), (w, half[1], z)), box('north', ratio, c + (0, m, 0), (hole, w, z)), box('south', ratio, c - (0, m, 0), (hole, w, z))]
    P = lambda f0=(0, 0, 0), A=None: [dict(part(x, f0, A), c=c.tolist()) for x in b]; L = {'push_x': P((1, 0, 0)), 'push_z': P((0, 0, 1)), 'spin_z': P(A=AS['spin_z']), 'spin_y': P(A=AS['spin_y']), 'stretch_z': P(A=AS['stretch_z']), 'pull': [part(b[0], (1, 0, 0)), part(b[1], (-1, 0, 0))]}
    return fin(f'frame-{ratio}-{hole}-{al}', b, L, al, [dict(name='hole', corner=(c + (-hole, -hole, -z)).tolist(), e1=[2 * hole, 0, 0], e2=[0, 2 * hole, 0])])


def fresh(seed, kind):
    """scenes of the same kinds with drawn sizes, places, ratios; the seed is the scorer's"""
    r = np.random.default_rng([seed, dict(press=1, block=2, sheet=3, bent=4, frame=5).get(kind)]); u = lambda a, b: round(float(r.uniform(a, b)), 3); ratio = round(float(10 ** r.uniform(0.3, 4)), 1); al = int(r.choice([0, 0, 1000, 10000])); c = (u(3.6, 4.4), 3, u(2.8, 3.2))
    if kind == 'press': s = press(ratio, round(float(10 ** r.uniform(-1.52, -.5)), 3), al, c, (u(.8, 1.2), u(.6, .9), u(.45, .65)), (u(1.3, 1.6), u(1., 1.3), u(.15, .25)))
    elif kind == 'block': s = block(ratio, u(.1, .6), al, c, (u(.8, 1.2), u(.6, 1.), u(.5, .7)))
    elif kind == 'sheet': s = sheet(ratio, u(.05, .12), 0., r.choice([None, u(.08, .3)]), al, c, (u(1.6, 2.1), u(1.2, 1.6)))
    elif kind == 'bent': s = sheet(ratio, u(.05, .12), u(2.5, 4.), r.choice([None, u(.08, .3)]), al, (c[0], 3, 2.8), (u(1.6, 2.1), u(1.2, 1.6)))
    else: s = frame(ratio, al, c, (u(.9, 1.2), u(.9, 1.2), u(.2, .35)), u(.2, .35))
    return dict(s, name=f'fresh-{kind}-{seed}')


def get(name):
    """'press-100-0.1-0', 'block-100-0.35-0', 'sheet-100-0.1-3.0-0.1-0' (thickness, bend radius, wall gap or None), 'frame-100-0.25-0', 'fresh-press-7'"""
    k, *a = name.split('-'); num = lambda t: None if t == 'None' else int(t) if t.isdigit() else float(t)
    if k == 'fresh': return fresh(int(a[1]), a[0])
    v = [num(t) for t in a]
    if k == 'carried': return carried(*v)
    if k == 'cant': return dict(cant(*v), name=name)
    return dict(press(*v) if k == 'press' else block(*v) if k == 'block' else sheet(*v) if k == 'sheet' else frame(v[0], v[2], hole=v[1]), name=name)


# ---- further scenes
_get = get
RIG = {k: v for k, v in AS.items() if k.startswith('spin')}
def rigid_loads(b): L = {'push_x': [part(b, (1, 0, 0))], 'push_y': [part(b, (0, 1, 0))], 'push_z': [part(b, (0, 0, 1))], **{k: [part(b, A=v)] for k, v in RIG.items()}}; L['spin_x'] = [part(b, A=((0, 0, 0), (0, 0, -1), (0, 1, 0)))]; return L
def about(axis, t): a = np.array(axis, float) / np.linalg.norm(axis); X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return (np.eye(3) + np.sin(t) * X + (1 - np.cos(t)) * X @ X).tolist()
def lowest(b): h = np.array(b['half']); s = np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing='ij'), -1).reshape(-1, 3) * h; return (s @ np.array(b['Q']).T)[:, 2].min()


def slanted(seed):
    """a block turned about any axis, drawn sizes, place, ratio, density"""
    r = np.random.default_rng([seed, 6]); u = lambda a, b: round(float(r.uniform(a, b)), 3); ratio = round(float(10 ** r.uniform(.3, 4)), 1); al = int(r.choice([0, 0, 1000, 10000])); c = (u(3.6, 4.4), u(2.9, 3.15), u(2.8, 3.2)); ax = r.normal(size=3); b = box('block', ratio, c, (u(.8, 1.2), u(.6, 1.), u(.5, .7)), about(ax, u(.1, .6))); return fin(f'fresh-slanted-{seed}', [b], block_loads(b), al)


def get(name):
    k, *a = name.split('-')
    if k == 'fresh' and a[0] == 'slanted': return slanted(int(a[1]))
    num = lambda t: t if t == 'rigid' else int(t) if t.isdigit() else float(t)
    v = [num(t) if t != 'None' else None for t in a] if k != 'fresh' else a; H = (1, .8, .6)
    if k == 'floor': b = box('block', v[0], (3.87, 3, .6 + v[1]), H); return fin(name, [b], block_loads(b), v[2])
    if k == 'ceil': b = box('block', v[0], (3.87, 3, 6 - .6 - v[1]), H); return fin(name, [b], block_loads(b), v[2])
    if k == 'side': b = box('block', v[0], (1 + v[1], 3, 3.06), H); return fin(name, [b], block_loads(b), v[2])
    if k == 'tfloor':                              # ratio, thickness (0: the block), tilt, gap of the lowest corner, al
        b = box('block' if not v[1] else 'sheet', v[0], (3.87, 3, 0), H if not v[1] else (2, 1.5, v[1] / 2), roty(v[2])); b['c'][2] = v[3] - lowest(b); return dict(fin(name, [b], block_loads(b) if not v[1] else sheet_loads(b), v[4]))
    if k == 'ghost':                               # the tilted block and a box of ratio 1 (water by another name) at height gap over its top corner, or beside it
        s = block(v[0], .35, v[1]); b = s['bodies'][0]; top = b['c'][2] - lowest(b); g = box('ghost', 1, (3.87, 3, top + v[2] + .3), (.8, .7, .3)); return dict(fin(name, [b, g], s['loads'], v[1]))
    if k == 'ghostsheet': s = sheet(v[0], .1, 0., None, v[1]); g = box('ghost', 1, (3.87, 3, 3.06 + .05 + v[2] + .3), (.8, .7, .3)); return fin(name, [s['bodies'][0], g], s['loads'], v[1])
    if k == 'two':                                 # two soft blocks, one over the other and shifted
        b = box('low', v[0], (3.6, 3, 2.4), (1, .8, .5)); d = box('high', v[1], (4.1, 3, 2.9 + v[2] + .4), (.9, .6, .4)); L = {f'{n}_{q["name"]}': [part(q, f)] for q in (b, d) for n, f in (('x', (1, 0, 0)), ('z', (0, 0, 1)))}
        L['squeeze'] = [part(b, (0, 0, 1)), part(d, (0, 0, -1))]; L['slide'] = [part(b, (1, 0, 0)), part(d, (-1, 0, 0))]; L['shear_low'] = [part(b, A=AS['shear_xz'])]; L['stretch_high'] = [part(d, A=AS['stretch_z'])]; return fin(name, [b, d], L, v[3])
    if k == 'curl': s = sheet(v[0], v[1], v[2], None, v[3], (3.87, 3, 2.6), (v[2], 1.)); return dict(s, name=name)
    if k == 'rtilt': b = box('block', 'rigid', (2.4, 3.07, 2.9), H, about((1, 2, 3), np.radians(35))); return fin(name, [b], rigid_loads(b), v[0])
    if k == 'rplate': b = box('sheet', 'rigid', (3.87, 3, v[1] + v[0] / 2), (2, 1.5, v[0] / 2)); return fin(name, [b], rigid_loads(b), v[2])
    if k == 'carried': return dict(carried(*v), name=name)
    return _get(name)


_get2 = get
def get(name):
    """'roll-RATIO-T-RAD-GAP-AL': sheet 4 x 2 x T bent to radius RAD, up to a nearly closed ring; GAP None: ring centre at mid-height, else lowest place that far over the floor"""
    k, *a = name.split('-')
    if k != 'roll': return _get2(name)
    v = [None if t == 'None' else float(t) for t in a]; s = sheet(v[0], v[1], v[2], None, int(v[4]), (3.87, 3, 3. - v[2] if v[3] is None else v[3] + v[1] / 2), (2, 1.)); return dict(s, name=name)


_get3 = get
def get(name):
    """'long-RATIO-T-RAD-HY-AL': the same bend, 2 HY wide in y, room 2 HY + 4 wide. 'swim-RATIO-RAD-AL': 8 x .3 x .1 in a room 12 x 6 x 6"""
    k, *a = name.split('-')
    if k not in ('long', 'swim'): return _get3(name)
    v = [float(t) for t in a]
    if k == 'long': r = [8., 2 * v[3] + 4, 6.]; s = sheet(v[0], v[1], v[2], None, int(v[4]), (3.87, r[1] / 2, 3. - v[2]), (2, v[3]))
    else: r = [12., 6., 6.]; s = sheet(v[0], .1, v[1], None, int(v[2]), (5.87, 3, 2.), (4., .15))
    return dict(s, name=name, room=r)
