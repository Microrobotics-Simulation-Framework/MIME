from v2 import *; from one import poses
import json
# is the constant the domain's own? other rooms, other ring depth; and 80 random poses with lines at 10^-U cells from a rim
for L in (4, 6, 10):
    H = .25; room = Room(0, 0, int(L/H), int(L/H), H); print('room', L, [pairconst(Mats(Disc(1., H, kind=k, inner=i, band=b), room, (L/2+.03, L/2-.05, .4))).round(4).tolist() for k, i, b in (('quin', 1, 2), ('lin', 1, 2), ('quin', .5, 1), ('quin', 1, 1), ('quin', .3, .5))])
r = np.random.default_rng(5); H = .125; room = Room(0, 0, 48, 48, H); bd = Disc(1., H); c = []
for i in range(60):
    x, y = [3+(s*H*10**-r.uniform(.5, 6)-z) % H for s, z in zip(r.choice([-1, 1], 2), r.choice([bd.D, bd.D-bd.B, -bd.D, bd.B-bd.D, 0], 2))]; c.append(pairconst(Mats(bd, room, (x, y, r.uniform(0, 6))))[1])
print('60 near poses, H 1/8:', min(c), max(c))
