"""Counts the numbers kept by a nested elimination on a 3-D box of Q2 cells (exact recursion on front sizes).

Unknowns: 3 velocity numbers a lattice node (2 nodes a cell and direction), r rows a cell.
A cluster is a box of cells; it is split by the node plane in the middle of its longest side.
A row leaves with the cluster in which the last node of its cell leaves.
"""
import sys, json
from functools import lru_cache

def prod(v):
    p = 1
    for a in v: p *= a
    return p

def count(dims, r, zcut=None):
    """dims in cells. Returns dict of totals. zcut: only clusters holding cell layer zcut are counted as kept
    (the others are equal copies of one another, kept once in 'templates')."""
    tot = dict(kept=0, work=0, kept_cut=0, maxfront=0)
    templates = {}

    def front(lens, flags, sepdim):
        nodes_i = [2 * l - 1 for l in lens]
        ext = [nodes_i[d] + flags[d][0] + flags[d][1] for d in range(3)]
        bnodes = prod(ext) - prod(nodes_i)
        bcells = prod(lens) - prod([max(lens[d] - flags[d][0] - flags[d][1], 0) for d in range(3)])
        if sepdim is None:
            e = 3 * prod(nodes_i) + r * (prod(lens) - bcells)
        else:
            oth = [d for d in range(3) if d != sepdim]
            e = 3 * prod([nodes_i[d] for d in oth]) + r * 2 * prod([max(lens[d] - flags[d][0] - flags[d][1], 0) for d in oth])
        b = 3 * bnodes + r * bcells
        return e, b

    def visit(lo, lens, flags):
        sd = max(range(3), key=lambda d: lens[d])
        if lens[sd] >= 2:
            m = lens[sd] // 2
            l1 = list(lens); l1[sd] = m; l2 = list(lens); l2[sd] = lens[sd] - m
            f1 = [list(f) for f in flags]; f1[sd][1] = 1
            f2 = [list(f) for f in flags]; f2[sd][0] = 1
            lo2 = list(lo); lo2[sd] = lo[sd] + m
            visit(lo, l1, f1); visit(lo2, l2, f2)
            e, b = front(lens, flags, sd)
        else:
            e, b = front(lens, flags, None)
        k = e * (e + 1) // 2 + e * b
        w = e ** 3 // 3 + e * e * b + e * b * b
        tot["kept"] += k; tot["work"] += w; tot["maxfront"] = max(tot["maxfront"], e + b)
        if zcut is not None:
            if lo[2] <= zcut < lo[2] + lens[2]:
                tot["kept_cut"] += k
            else:
                templates[(tuple(lens), tuple(map(tuple, flags)))] = k

    visit([0, 0, 0], list(dims), [[0, 0], [0, 0], [0, 0]])
    n = 3 * prod([2 * l - 1 for l in dims]) + r * prod(dims)
    tot["n"] = n; tot["vectors"] = tot["kept"] / n
    if zcut is not None:
        tot["kept_templates"] = sum(templates.values()); tot["vectors_cut"] = (tot["kept_cut"] + tot["kept_templates"]) / n
    return tot

if __name__ == "__main__":
    import os
    os.makedirs("out", exist_ok=True)
    res = []
    for r in (1, 4):
        for N in (4, 8, 14, 16, 32, 64, 128):
            t = count((N, N, N), r, zcut=N // 2); t.update(kind="box", N=N, r=r); res.append(t); print(json.dumps(t), flush=True)
        for (M, c) in ((16, 4), (32, 4), (64, 4), (128, 4), (256, 4), (512, 4), (64, 8), (256, 8)):
            t = count((M, M, c), r); t.update(kind="slab", M=M, c=c, r=r); res.append(t); print(json.dumps(t), flush=True)
    json.dump(res, open("out/bytes3d.json", "w"))
