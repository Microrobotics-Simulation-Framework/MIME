"""more 2-D cases, written like cases25.py"""
from cases25 import *
from cases25 import _V, _rot, _xy, _facing, _open, _mo, _say_c
CASES = {}
# H1: gaps 0.3 and 0.03; an ellipse with half axes 8 and 3 turned 25 degrees, 0.02 over the wall; a cylinder of radius 2 between walls, 0.05 below and 0.02 above
for g in (0.3, 0.03): CASES[f"H1.g{g}"] = dict(_xy(letter="H1"), box=box(-18, 18, 0, 24), bodies=[rigid(disc((0, R + g), R))], named=_facing(0, g))
_a = np.deg2rad(25); _h = np.hypot(8 * np.sin(_a), 3 * np.cos(_a)); _x = -(64 - 9) * np.sin(_a) * np.cos(_a) / _h                        # _x: the lowest point, from the centre
CASES["H1.ellipse"] = dict(_xy(letter="H1"), box=box(-18, 18, 0, 24), bodies=[rigid(ellipse((0.6, _h + .02), 8., 3., _a))], named=_facing(0.6 + _x, 0.02))
CASES["H1.twowalls"] = dict(_xy(letter="H1"), box=box(-12, 12, 0, 4.07), bodies=[rigid(disc((0.7, 2.05), 2.0))], named=dict(low=((.7, .025), 0.), high=((.7, 4.06), 0.), highwall=((.7, 4.069), 0.), highface=((.7, 4.051), 0.)))
# H2: radius 0.06 and 0.17 (stream and box); two strands at gap 0.05; a sharp plate 3 x 0.12 at 40 degrees to the wall, nearest corner 0.2 away
for a in (0.17, 0.06):
    CASES[f"H2.stream.a{a}"] = dict(letter="H2", eq="stokes", box=box(-12, 12, -12, 12, velocity=(1., 0.)), bodies=[rigid(disc((0, 0), a))], motions=dict(stream={}), report="F, T", named=dict(top=((0, a - .001), 0.)))
    CASES[f"H2.a{a}"] = dict(_xy(letter="H2"), box=box(-12, 12, -12, 12), bodies=[rigid(disc((-4.0, 3.0), a))], named=dict(top=((-4., 3 + a - .001), 0.), middle=((-4., 3.), 0.)))
_t = np.deg2rad(50); _e = _V(np.cos(_t), np.sin(_t)); _m = _V(-_e[1], _e[0]); _c = _V(2., 3.)
CASES["H2.pair"] = dict(letter="H2", eq="stokes", box=box(-12, 12, -12, 12), bodies=[rigid(disc(_c + .125 * _e, .1)), rigid(disc(_c - .125 * _e, .1))], axes=(tuple(_e), tuple(_m)), report="F, T, F1, T1",
    motions={f"b{i}.{m}": {i: v} for i in (0, 1) for m, v in (("squeeze", (tuple(_e), 0)), ("slide", (tuple(_m), 0)), ("rotate", ((0, 0), 1)))}, named=dict(mid=(_c, _t + np.pi / 2), top=(_c + .224 * _e, _t + np.pi / 2)))
_p = np.deg2rad(40); _y = .2 + 1.5 * np.sin(_p) + .06 * np.cos(_p); _pl = rectangle(1.5, .06, (3.0, _y), _p)
CASES["H2.plate"] = dict(_xy(letter="H2"), box=box(-12, 12, 0, 24), bodies=[rigid(_pl)], sharp=True, named=dict(inside=(_pl.world((0, .059)), _p), outside=(_pl.world((0, .061)), _p), middle=((3., _y), _p), wall=((3., .001), 0.)))
# H3: a narrow groove of 0.3; 5 fins of half-thickness 0.2 leaning 20 degrees; the finned body of S3 with one round fin tip 0.05 from the bottom wall
CASES["H3.groove0.3"] = dict(grooved_case(2.5, 0.3), letter="H3")
CASES["H3.fins5"] = dict(finned_case(5, .2, np.deg2rad(20), (-1.0, 0.7), 0.35), letter="H3")
_th = -np.pi / 2 + 0.12; _cy = -(5.7 * np.sin(_th)) + .3 + .05; _c3 = _V(0.8, _cy)                      # tip centre 5.7 out along the fin; lowest point of the tip 0.05 over y = 0
_f = finned_case(4, .3, 0., _c3, _th, box(-13, 13, 0, 22)); _tip = _c3 + 5.7 * _V(np.cos(_th), np.sin(_th))
CASES["H3.fintip"] = dict(_f, letter="H3", film=True, named=dict(_f["named"], **_facing(_tip[0], .05)))
# H5: a cylinder blocking 60 %, 1.3 off the centre line
CASES["H5.b60"] = dict(channel(4.8, 1.3), letter="H5")
# H4: Poisson ratio 0.49; a soft ellipse, half axes 8 and 4, turned 25 degrees; a soft disc 0.2 from a rigid disc that moves
CASES["H4.disc.nu0.49"] = dict(soft_case([soft(disc((0, 0), R), .49, G_S)], _open(-12, 12, -12, 12), dict(squeeze=(0, squeeze_load))), letter="H4", named=dict(face=((0., 5.999), 0.0)))
for nu in (.3, .4999): CASES[f"H4.ellipse.nu{nu}"] = dict(soft_case([soft(ellipse((.3, -.4), 8., 4., _a), nu, G_S)], _open(-12, 12, -12, 12), dict(squeeze=(0, squeeze_load)), _V(.3, -.4) + _V(*[_rot(v, _a) for v in ((8, 0), (0, 4), (0, -4), (8 * np.sqrt(.5), 4 * np.sqrt(.5)), (4, 0), (0, -2))]).reshape(-1, 2)), letter="H4")
_w = _V(np.cos(np.deg2rad(-35)), np.sin(np.deg2rad(-35)))
CASES["H4.besiderigid"] = dict(soft_case([soft(disc(-4.1 * _w, 4.), .3, G_S), rigid(disc(4.1 * _w, 4.))], _open(-14, 14, -11, 11), dict(moved=(0, push(0, 0)))), letter="H4", rigid_velocity={1: lambda t: BETA * pulse(t) * _V(-.8, .3)}, named=dict(mid=((0., 0.), np.deg2rad(55))))
# H6: the stadium free at density 0.5 with spin; a free ellipse settling towards the wall under a constant force
CASES["H6.stadium"] = dict(_mo(box(-14, 14, -13, 13), [free(stadium(2, 4, (1., .5), -.5), .5)], .04, 2.0, V0=(-3., 2.), Om0=-1.2, report=_say_c), letter="H6")
CASES["H6.settle"] = dict(_mo(box(-12, 12, 0, 20), [free(ellipse((0., 4.6), 4., 2., .5), 1.5, (0., -150.))], .04, 2.0, report=_say_c), letter="H6")
if __name__ == "__main__":
    self_test(CASES)
    for k, c in CASES.items(): print(k, list(c["motions"]), list(c.get("named", {})), [p["c"].round(4).tolist() for p in c["bodies"]], "least gap to the wall %.6f" % min(piece_sd(c["box"], q.polygon(.0005)).min() for p in c["bodies"] for q in p["curves"]))
