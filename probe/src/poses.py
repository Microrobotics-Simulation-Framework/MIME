"""Rest poses of one box in the level room 8 x 6 x 6: name -> centre, half sides, rotation."""
import numpy as np


def rot(axis, deg):
    k = np.array(axis, float) / np.linalg.norm(axis)
    Q = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * Q + (1 - np.cos(a)) * Q @ Q


Z = (0, 0, 1)
BOX = (1.0, 0.8, 0.6)
POSES = dict(
    level=((2.4, 3.07, 2.9), BOX, rot(Z, 0)),
    slant=((2.55, 2.2, 2.9), BOX, rot(Z, 30)),
    tilted=((2.4, 3.07, 2.9), BOX, rot((1, 2, 3), 35)),
    plate=((3.1, 3.07, 2.9), (1.0, 0.8, 0.05), rot(Z, 0)),
    plate2=((3.1, 3.07, 2.9), (1.0, 0.8, 0.05), rot((1, 2, 3), 35)),
    rod20=((4.1, 3.07, 2.9), (1.0, 0.1, 0.1), rot(Z, 0)),
    rod06=((4.1, 3.07, 2.9), (1.0, 0.03, 0.03), rot(Z, 0)),
    rod02=((4.1, 3.07, 2.9), (1.0, 0.01, 0.01), rot(Z, 0)),
    sheet=((3.1, 3.07, 2.9), (1.0, 1.0, 0.01), rot(Z, 0)),
    near05=((1.05, 3.07, 2.9), BOX, rot(Z, 0)),
    corner=((1.1, .9, .7), BOX, rot(Z, 0)),
    near=((1.1, 3.07, 2.9), BOX, rot(Z, 0)))
