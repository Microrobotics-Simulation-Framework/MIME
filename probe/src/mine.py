"""mine.py: scenes for joined bodies and small bodies: an L as one outline and as two and three welded pieces, three in a row with the softest in the middle (turned; also overlapping coats), small balls. No other seat's scenes."""
import os, json, numpy as np, gen8
H = os.path.dirname(os.path.abspath(__file__)); c = [4., 3.]
def box(a, b, c, d): return [[a, b], [c, b], [c, d], [a, d]]
def put(n, B, W=(), th=.3):
    B = [gen8.body(np.array(P, float), gen8.rigid(c, th), s) for P, s in B]; json.dump(gen8.scene(n, 'joined', B, welds=[list(w) for w in W]), open(H+'/scenes/'+n+'.json', 'w'))
L = [[-.7, -.6], [.8, -.6], [.8, -.15], [-.25, -.15], [-.25, .7], [-.7, .7]]; s = 1e3
K = [-.25, -.15]; up = [[-.7, -.6], [-.25, -.6], K, [-.25, .7], [-.7, .7]]; low = [[-.7, -.6], [.8, -.6], [.8, -.15], K, [-.7, -.15]]      # the place where one piece's corner lies on the other's side is a vertex of both
put('w-one', [(L, s)]); put('w-two', [(up, s), (box(-.25, -.6, .8, -.15), s)], [(0, 1)])
put('w-two-other', [(low, s), (box(-.7, -.15, -.25, .7), s)], [(0, 1)])
put('w-two-unlike', [(up, 1e4), (box(-.25, -.6, .8, -.15), 1e2)], [(0, 1)])
put('w-row', [(box(-1., -.3, -.35, .3), 1e4), (box(-.35, -.3, .3, .3), 30.), (box(.3, -.3, 1., .3), 1e4)], [(0, 1), (1, 2)], .2)
put('w-row-thin', [(box(-.9, -.4, -.15, .4), 1e3), (box(-.15, -.4, .15, .4), 20.), (box(.15, -.4, 1., .4), 1e4)], [(0, 1), (1, 2)], .5)
put('w-row-stiff', [(box(-1., -.3, -.35, .3), 1e2), (box(-.35, -.3, .3, .3), 1e4), (box(.3, -.3, 1., .3), 30.)], [(0, 1), (1, 2)], .2)
for n, R, k in (('b-05', .05, 'rigid'), ('b-05-soft', .05, 100.), ('b-15', .15, 'rigid')): put(n, [(gen8.disc(R, 160), k)])
