"""api.py: the frozen form (VE2) for new scenes. One told rigid body in a closed room at rest, viscosity 1.
  bd, room = make('disc', cell, L=(8, 6), R=.8)  |  make('box', cell, box=(2., 1.6))  |  make('star', cell, outline=[[x, y], ...])   (anti-clockwise, straight sides, seen whole from its middle; `pose` places its middle of area)
  O = told(bd, room, density, step, T, pose, rate)      pose(t) -> (x, y, turn), rate(t) -> its exact speed. O[k]: t, F (force x, y, torque of the body on the water), E, W, D, handed, n, pieces, again, div, extra
  F = held(bd, room, (x, y, turn), density/step, (Vx, Vy, spin), old=None)     one step; density/step = 0: slow flow without inertia; old(points n x 2) -> the flow the matter brings
The body's grid must stay inside the room (it stops if not): disc reaches R + .4 + 1.5 cells, box half sides + the same, star its farthest corner + the same. A step should carry the body less than about half a cell."""
from march2 import *
from sweep import held
def make(kind, cell, L=(8., 6.), R=.8, box=(2., 1.6), outline=None, first=None, deep=.4, band=1.5):
    room = Room(0, 0, round(L[0]/cell), round(L[1]/cell), cell); i = deep/cell
    if kind == 'disc': return Disc(R, cell, first=grade(deep, first or .01, 2., cell)[1:-1]/cell, inner=i, band=band), room
    if kind == 'box': return Box(*box, cell, first=first or .005, grow=2., inner=i, band=band), room
    return Star(outline, cell, first=first or .005, grow=2., deep=deep, band=band), room
def told(bd, room, density, dt, T, pose, rate, log=None): return march('told', dict(pose=lambda t: np.asarray(pose(t), float), rate=lambda t: np.asarray(rate(t), float)), bd, room, density, dt, T, log=log)
if __name__ == '__main__':                         # must print the same forces as march2.py glide-box FLAGSHIP cell=.5 dt=.05 T=.2
    import scene9; s = scene9.march('glide-box', 'FLAGSHIP')
    for k in ('box', 'star'): bd, room = make(k, .5, outline=[[-1, -.8], [1, -.8], [1, .8], [-1, .8]]); print(k, [np.round(r['F'], 3).tolist() for r in told(bd, room, 100., .05, .2, s['pose'], s['rate'])])
    print('one step', held(bd, room, (4., 3., .2), 2000., (1, 0, 0)).round(3))
