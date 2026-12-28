"""Scenes of scenes.py for box3.py: told motion, clock `way` (soft: speed sin^2(pi t / .8) until t = .4, then 1; sudden: 1)."""
import numpy as np
import scenes
T0 = .4


def way(start):
    if start == 'sudden': return (lambda t: t), (lambda t: 1.)
    return (lambda t: t / 2 - T0 / (2 * np.pi) * np.sin(np.pi * t / T0) if t < T0 else t - T0 / 2), (lambda t: np.sin(np.pi * t / T0 / 2) ** 2 if t < T0 else 1.)


def scene3(name, start, rho):
    sc = scenes.scene(name + '-mid-b'); s, v = way(start)
    return dict(half=sc['body']['half'], room=sc['room']['hi'], free=False, pose=lambda t: scenes.pose(sc, s(t)), rate=lambda t: tuple(v(t) * q for q in scenes.rate(sc, s(t))))
