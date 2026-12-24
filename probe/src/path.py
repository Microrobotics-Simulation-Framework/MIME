"""the declared range: one parameter t in [0, 1]. numpy only."""
import numpy as np
R = 6.; BETA = float(np.arcsin(0.075)); A = -(0.3 + BETA); XL = 1.2 * float(np.cos(BETA)); O0 = (0.37, 0.21); BOX = (-18., 18., 0., 24.)
def gap(t): return 0.1 - 0.09 * t
def pose(t):
    c, s = np.cos(A), np.sin(A); return (float((O0[0] - XL * t * c) % 1.0), float((O0[1] + XL * t * s) % 1.0), A)
def lat(p, t):
    """lattice coordinates (not reduced mod 1) of the world point p of the geometry at parameter t (the geometry slides by XL t along the wall)"""
    c, s = np.cos(A), np.sin(A); x, y = p[0] + XL * t, p[1]; return np.array([x * c + y * s - O0[0], -x * s + y * c - O0[1]])
def centre(t): return lat((0., R + gap(t)), t)
