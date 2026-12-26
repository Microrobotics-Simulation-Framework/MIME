"""guard.py: the check of impossible motions at the set-up of a flow code. ask(rig) before the assembly, take(...) after it.
rig.motions: velocities asked, a column a motion (6 bodies x m); not set: every unit motion of every body. ask() raises ImpossibleMotion (rooms.py) if a sealed room would have to change its volume.
rig.motions = 'free': all motions that ask no net flow (a basis); the free body is then solved in them, which is the row "no net flow into this room", its pressure the multiplier."""
import numpy as np
import rparts
from rooms import Rooms, ImpossibleMotion


def like(p):
    k = type(p).__name__
    return rparts.Ellipsoid(p.c, p.r, p.R) if k == 'Ellipsoid' else rparts.Capsule(p.p0, p.p1, p.rad) if k == 'Capsule' else rparts.Box(p.c, p.hs, p.R)


def shapes(r):
    """bodies and vessel of the three kinds of scene the codes know"""
    if hasattr(r, 'bodies'):
        return [rparts.Body([like(p) for p in b.parts], b.centre, b.length) for b in r.bodies], like(r.cavity)
    if hasattr(r, 'boxes'):                                         # boxes fixed in a box: no body moves
        lo, hi = np.array(r.lo, float) * np.ones(3), np.array(r.hi, float) * np.ones(3)
        return [rparts.Body([rparts.Box(.5 * (a + b), .5 * (b - a)) for a, b in r.boxes])], rparts.Box(.5 * (lo + hi), .5 * (hi - lo))
    import geom
    return [rparts.Body([rparts.Ellipsoid(r.C0, getattr(geom, 'A', 3.0))])], rparts.Ellipsoid(r.C1, getattr(geom, 'Bb', 7.0))


def ask(rig):
    M = getattr(rig, 'motions', None)
    if hasattr(rig, 'boxes') and M is None:
        return None                                                 # nothing moves there
    R = rig.rooms = Rooms(*shapes(rig))
    if isinstance(M, str):
        M = R.free()
    if M is not None:
        M = np.asarray(M, float).reshape(6 * R.g.nb, -1)
    R.refuse(M)
    return M


def stored(o, edges, M=None):
    """the code's own data: net outflow of each room of its cells. rooms (a number a leaf), net, bound = (number of terms) x (rounding) x (sum of their sizes)"""
    nl = len(o.net)
    up = list(range(nl))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for a, b in edges:
        up[root(a)] = root(b)
    u, q = np.unique([root(i) for i in range(nl)], return_inverse=True)
    N, S, n = np.zeros((len(u), o.net.shape[1])), np.zeros((len(u), o.net.shape[1])), np.bincount(q, o.net_terms)
    np.add.at(N, q, o.net)
    np.add.at(S, q, o.net_size)
    if M is not None:
        N, S = N @ M, S @ abs(M)
    return q, N, n[:, None] * np.finfo(float).eps * S


def even(o, edges, net):
    """the wall fluxes of a body that leaves the vessel come from the cuts and close to the cut error only. What a room is left with in the motions geometry allows is taken off its leaves, each by its share of the
    wall flux: rows and loads then fit each other to rounding. net: the leaves' outflow (leaves, motions); returns the change"""
    if not o.rig.out or getattr(o.rig, 'rooms', None) is None:
        return 0 * net
    q, S, _ = stored(o, edges)
    Z = o.rig.rooms.free()
    w = o.net_size[:, [6 * j + i for j in sorted(o.rig.out) for i in range(6)]].sum(1)
    w = w / np.maximum(np.bincount(q, w), 1e-300)[q]
    o.evened = float(abs(S @ Z).max())
    return -w[:, None] * (S @ Z @ Z.T)[q]


def take(o, M, names, edges):
    """the loads of the unit motions combined to those asked; o.net_mark: motions for which the code's own data still ask a room of its cells for a net flow, and how much"""
    rig = o.rig
    if isinstance(getattr(rig, 'motions', None), str):              # also without what the stored data ask: a body that passes through another wall has it counted by whole cells
        rig.kept = M                                                # all motions geometry allows; nothing dropped for the stored data
    _, N, E = stored(o, edges, M)
    o.net_mark = [(int(j), float(abs(N[:, j]).max())) for j in np.flatnonzero((abs(N) > E).any(0))]
    if o.net_mark:
        print('WARNING: the stored data ask a sealed room of cells for a net flow, motion and size:', ', '.join('%d: %.1e' % x for x in o.net_mark), flush=True)
    if M is None:
        return
    for q in names + ('net',):
        setattr(o, q, getattr(o, q) @ M)
    o.D0 = M.T @ o.D0 @ M


def free_body(rig, Z, E, f):
    """velocities under the forces f, from the resistance E in the motions Z; and the pressure of each room (up to one constant where all rooms share a motion)"""
    a = np.linalg.solve(E, Z.T @ f)
    return Z @ a
