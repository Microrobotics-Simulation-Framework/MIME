"""mean force of the first cell from rest: 2 x least energy at a = 100"""
import near, scenes, numpy as np, json
f = near.FORMS['T']()
for k, m in scenes.MOVE.items():
    if k == 'carried': continue
    sc, P, off = m(.5); E, _ = f.near(sc, P, off, .5, [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]]], [None]*3, 100., np.zeros((1, 2))); print(k, np.round(2*E, 1).tolist(), scenes.FORCE.get(k))
