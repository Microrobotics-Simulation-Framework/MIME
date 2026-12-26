"""film to open water, one body over the floor (references: R5W2's): python wide.py H 'level:.5,plate:.1' [key=val]"""
import sys, json, time, numpy as np, near, iface, scenes, vform
from hard import work
REF = {(k, g): np.array(R) for k, g, R in json.load(open('ref_wide.json'))}
def rounded(a=2.4, b=1.6, r=.3, n=6):
    P = []
    for (x, y, t0) in ((a/2-r, -b/2+r, -np.pi/2), (a/2-r, b/2-r, 0), (-a/2+r, b/2-r, np.pi/2), (-a/2+r, -b/2+r, np.pi)): P += [[x+r*np.cos(t0+np.pi/2*k/n), y+r*np.sin(t0+np.pi/2*k/n)] for k in range(n+1)]
    return P
def make(s, g):
    b = {'level': lambda: iface.box((4.3, .8+g), 2.4, 1.6), 'tilt': lambda: iface.box((4.3, g+scenes.low(.1)), 2.4, 1.6, .1), 'nook': lambda: iface.box((1.2+g, .8+g), 2.4, 1.6), 'plate': lambda: iface.box((4.3, .025+g), 2.4, .05), 'thick': lambda: iface.box((4.3, .25+g), 2.4, .5), 'round': lambda: iface.poly(rounded(), 0, (4.3, .8+g), 0., (0, 0))}[s](); return iface.scene(s, 't', scenes.ROOM, [b])
if __name__ == '__main__':
    for z in sys.argv[3:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
    F = near.FORMS['V']()
    for z in sys.argv[2].split(','):
        k, g = z.split(':'); g = float(g); R = work(F, make(k, g), 1, float(sys.argv[1])); w = 100*(np.sort(np.linalg.eigvals(np.linalg.solve(REF[k, g], R)).real)[[0, -1]]-1); print('%-6s h %s gap %-5g low %7.2f high %7.2f' % (k, sys.argv[1], g, *w), np.round(100*(np.diag(R)/np.diag(REF[k, g])-1), 2), F.info['points'], 'res %.0e' % F.info['res'], flush=True)
