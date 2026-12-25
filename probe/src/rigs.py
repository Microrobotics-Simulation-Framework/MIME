"""rigs.py: one scene for both codes: ball (radius 1.5) in a room or a tube, near the floor at z = 0; the lattice, the boxes of each level.
Case name: WALL GAP LINE ARM, e.g. dict(wall='flat', gap=.01, delta=-1e-6, arm='A'). delta: height of the lattice line next to the floor
(whole cells; h = 1): under the floor if negative. body: the same, but the line lies delta above the ball's lowest point.
Arms: A the lattice ends at that line where it is under the floor (no cell on the dry side), the levels as the rule gives them.
B one whole cell more on every side, the levels by the same rule (so the dry side has the film's level).
X as B, but the box of the finest level ends at the line: beyond it the next coarser level. D = X with the tie rule 'wet'.
P = A with the planted misreading (one level).
C as B, but the boxes of ALL levels end at the line: whole cells laid on the dry side. K = C with ties followed through all levels (the
codes do not do that). W = C with the tie rule 'wet'."""
import numpy as np
A0 = 1.5
LEV = {.1: 3, .03: 4, .01: 5}


def scene(wall='flat', gap=.1, delta=-.37, arm='A', L=None, body=False, refine=0, shift=(.31, .17), m=2.0, alone=False):
    h = 1.0 / 2**refine
    L = LEV[gap] if L is None else L
    lo, hi, tube = np.array([0., 0, 0]), np.array([6.3, 6.3, 6.4]), None
    if wall == 'tube':
        tube = (3.15, 3.15, 3.15)
    c = np.array([3.05, 3.15, 3.1 if alone else gap + A0])
    if wall == 'tube' and not alone:
        c[1] = 3.15                                                  # lowest line of the tube is z = 0 at y = 3.15
    zref = c[2] - A0 if body else 0.0
    anchor = np.array([-shift[0], -shift[1], (zref + delta) % h if body else delta])
    if body:
        anchor[2] -= h if anchor[2] > 0 else 0
    eps = 1e-12
    j0 = np.floor((lo - anchor) / h + eps).astype(int)
    j1 = np.ceil((hi - anchor) / h - eps).astype(int)
    if delta > 0 and not body:
        j0[2] = -1
    if arm in 'BXDCKW':
        j0, j1 = j0 - 1, j1 + 1
    film = np.sqrt(2 * A0 * gap)
    box = [(j0, j1)]                                                 # in level cells, counted from the anchor
    mid = np.array([c[0], c[1], c[2] - A0 - (0 if alone else gap / 2)])
    line = int(round((zref + delta - anchor[2]) / h)) if body else 0
    for k in range(1, L + 1):
        hp = h / 2**(k - 1)
        hk, hl = 1 / 2**k, 1 / 2**L                                  # the boxes keep their size when the lattice is refined
        hw = np.array([m * film + 3 * (hk - hl)] * 2 + [3 * hk])     # sideways m film lengths, each coarser box wider; 3 cells up and down
        p0 = np.floor((mid - hw - anchor) / hp + eps).astype(int)
        p1 = np.ceil((mid + hw - anchor) / hp - eps).astype(int)
        if (k == L and arm in 'XD') or arm in 'CKW':
            if body:
                p1[2] = line * 2**(k - 1)
            else:
                p0[2] = 0
        q0, q1 = box[-1]
        p0, p1 = np.maximum(p0, q0), np.minimum(p1, q1)
        box.append((2 * p0, 2 * p1))
    # everything moved by -anchor, so that the lattice lines are exact binary numbers (the second code needs that)
    c, lo, hi = c - anchor, lo - anchor, hi - anchor
    if tube:
        tube = (tube[0] - anchor[1], tube[1] - anchor[2], tube[2])
    org = h * j0
    boxes = [(b0 - j0 * 2**k, b1 - b0) for k, (b0, b1) in enumerate(box)]
    return dict(c=c, a=A0, lo=lo, hi=hi, tube=tube, h=h, L=L, org=org, boxes=boxes, tie=dict(D='wet', W='wet', P='plant').get(arm, 'as is'), chain=arm in 'KW',
                laid=int(sum(np.prod(n) for _, n in boxes) - sum(np.prod(n) // 8 for _, n in boxes[1:])))


def parse(s):
    """'flat:.01:-1e-6:A' with options after it: ':body', ':alone', ':L6', ':r1', ':m4', ':sx,y'"""
    q = s.split(':')
    kw = dict(wall=q[0], gap=float(q[1]), delta=float(q[2]), arm=q[3])
    for o in q[4:]:
        if o in ('body', 'alone'):
            kw[o] = True
        elif o[0] == 'L':
            kw['L'] = int(o[1:])
        elif o[0] == 'r':
            kw['refine'] = int(o[1:])
        elif o[0] == 'm':
            kw['m'] = float(o[1:])
        elif o[0] == 's':
            kw['shift'] = tuple(float(x) for x in o[1:].split(','))
    return kw
