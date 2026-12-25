"""Named cases: lattice size and rectangles (x0, x1, y0, y1); rect 0 is the moving body."""

def case(name, s=0.0, N=12):
    if name == 'plain':
        return N, [(4.3, 7.1, 5.2, 6.9)]
    if name == 'film':                       # body at distance s from the right wall: a film inside one cell column
        return N, [(8.37, N - s, 3.3, 8.6)]
    if name == 'filmx':                      # the same film, cut by cells over its length only at its ends
        return N, [(8.37, N - s, 3.3, 4.6)]
    if name == 'strip':                      # fixed block whose left side is s beyond a lattice line: strips along the lattice
        return N, [(6.3, 8.1, 6.2, 8.4), (3 + s, 5.6, 2.4, 5.7)]
    if name == 'corner':                     # two fixed blocks leave a corner piece of s x s in cell (3, 4)
        return N, [(6.3, 8.1, 7.2, 9.4), (3 + s, 7.0, 2.5, 6.5), (1.5, 3 + s + 0.2, 4 + s, 6.5)]
    if name == 'throat':                     # a wall across the box with one opening of width s on a lattice line's face
        return N, [(2.3, 4.1, 5.2, 6.9), (6.4, 6.8, -1.0, 7.0), (6.4, 6.8, 7.0 + s, N + 1.0)]
    if name == 'throatc':                    # the same opening cut by a lattice line: two wet faces of s/2
        return N, [(2.3, 4.1, 5.2, 6.9), (6.4, 6.8, -1.0, 7.0 - 0.5 * s), (6.4, 6.8, 7.0 + 0.5 * s, N + 1.0)]
    if name == 'birth':                      # the body's left side is s beyond a lattice line (s < 0: before the pieces exist)
        return N, [(5 + s, 7.6, 4.3, 7.4)]
    if name == 'sliver':                     # two fixed blocks leave a slot of width s between two open regions, inside one cell row
        return N, [(8.3, 9.7, 2.2, 3.9), (2.5, 6.5, 5.0 + s, 7.3), (2.5, 6.5, 3.2, 5.0)]
    if name == 'piston':                     # the body slides through a hole in a wall; two leaks of width s inside cells
        return N, [(4.3, 8.9, 5.2, 6.9), (6.4, 6.8, -1.0, 5.2 - s), (6.4, 6.8, 6.9 + s, N + 1.0)]
    if name == 'pistonc':                    # the same with the leaks cut by a lattice line: wet faces of length s
        return N, [(4.3, 8.9, 5.2, 6.9), (6.8, 7.2, -1.0, 5.2 - s), (6.8, 7.2, 6.9 + s, N + 1.0)]
    if name == 'throatl':                    # a wall across the box, cut by a lattice line, one opening of width s: a wet face of length s joins the halves
        return N, [(2.3, 4.1, 5.2, 6.9), (6.8, 7.2, -1.0, 7.3), (6.8, 7.2, 7.3 + s, N + 1.0)]
    if name == 'plainn':                     # one body, sizes in units of the box
        return N, [(0.36 * N, 0.59 * N, 0.43 * N, 0.575 * N)]
    if name == 'causea':                     # two plates leave cell (4, 4) joined to the rest of its 2 x 2 merge only by a wet face of length s; outside the merge it is joined strongly
        return N, [(6.6, 8.4, 3.3, 4.6), (4.9, 5.1, 3.5, 4.95 - s), (3.5, 5.1, 4.95, 5.2)]
    if name == 'filmn':                      # a film of gap s whose length grows with the box: 0.6 N cells
        return N, [(0.7 * N, N - s, 0.21 * N, 0.81 * N)]
    raise KeyError(name)
