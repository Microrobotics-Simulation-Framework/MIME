"""case names for the second set of scenes: s:WALL:GAP:HEIGHT:A[:L..] = a ball in a room or a tube whose wall lies HEIGHT over (or under) a parallel lattice plane."""
import rigs


def radius(name):
    return 3.0


def inside(rig):
    return 1.0


def make(name):
    from geom import Rig
    r = Rig(rigs.scene(**rigs.parse(name[2:])))
    r.ecc = r.lo[2] - round(r.lo[2])
    return r
