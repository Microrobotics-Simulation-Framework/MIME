"""polys.py: outlines by name, corners in order (counter-clockwise), placed over the unit disc at the origin with least gap 'gap'; dx moves them sideways. Second value: the middle that sees the whole outline."""
import numpy as np
def rot(P, t): return P @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
def outline(name, gap, dx):
    kind, _, t = name.partition('@'); t = float(t or 0)
    if kind == 'psq': P = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * .5
    if kind == 'ptri': P = np.array([[0, -1], [np.sqrt(3) / 2, .5], [-np.sqrt(3) / 2, .5]]) / np.sqrt(3)          # side 1, corner down
    if kind == 'pfin': P = np.array([[0, 0], [.12, .8], [-.12, .8]]) - [0, .5]                                    # a needle: 17 degree corner down
    if kind == 'p40': a = np.deg2rad([0, 80, 200]); P = .6 * np.stack([np.cos(a), np.sin(a)], 1); s = -np.pi / 2 - np.arctan2(*(np.mean(P, 0) * -1 + P[2])[::-1]); P = rot(P - np.mean(P, 0), s)       # 80, 60, 40 degrees; the 40 degree corner down
    if kind == 'pchev':                                                                                          # notch of 140 degrees facing the disc
        h = np.deg2rad(70); w = .8; e = np.array([np.sin(h), -np.cos(h)]) * w; P = np.array([[0, 0], e * [-1, 1], [-e[0], .55], [e[0], .55], e])[::-1]
        return P + [dx, (1 + gap) / np.sin(h)], np.array([dx, (1 + gap) / np.sin(h) + .25])
    P = rot(P, t); k = np.argmin(np.round(P[:, 1], 9)); off = -P[k] if kind != 'psq' or t else np.array([0, -P[k, 1]])
    return P + off + [dx, 1 + gap], off + [dx, 1 + gap]
