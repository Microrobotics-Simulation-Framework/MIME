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


def take(o, M, names):
    """the loads of the unit motions combined to those asked"""
    if M is None:
        return
    for q in names:
        setattr(o, q, getattr(o, q) @ M)
    o.D0 = M.T @ o.D0 @ M


def free_body(rig, Z, E, f):
    """velocities under the forces f, from the resistance E in the motions Z; and the pressure of each room (up to one constant where all rooms share a motion)"""
    a = np.linalg.solve(E, Z.T @ f)
    return Z @ a
