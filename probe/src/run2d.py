"""run2d.py GROUP OUT: the case lists of the 2-D sliver study."""
import sys
from sl2 import run
def S(name, **k): k['name'] = name; k.setdefault('fl', 0); return k
G = {}
dels = ['1e-6', '1e-9', '1e-10', '1e-11', '2e-12', '1e-12', '5e-13', '1e-13', '1e-15']
# A: exact arithmetic, strips, same side: smooth in delta and tilt?
G['A0'] = [S('A', mode='ex', delta=d, tilt='0') for d in dels] + [S('A', mode='ex', delta=d, tilt='0', nf=7) for d in ('1e-10', '1e-12')]
for t in ('1e-16', '1e-15', '1e-14', '1e-13'):
    G['A' + t] = [S('A', mode='ex', delta=d, tilt=t) for d in dels if float(d) > 2 * float(t)]
# B: floats, absolute coordinates, no rule; wall and face points differ from volume points (nf 7) or coincide (nf 5)
for nf in (5, 7):
    G['B%d' % nf] = [S('B', mode='abs', nf=nf, delta=d, tilt=t, fl=1) for d in ('1e-9', '1e-10', '1e-11', '1e-12') for t in ('0', '1e-16', '1e-15', '1e-14', '1e-13') if float(d) > 2 * float(t)]
G['B7x'] = [S('Bx', mode='ex', nf=7, delta=d, tilt=t) for d in ('1e-10', '1e-11', '1e-12') for t in ('0', '1e-15', '1e-14')]
# C: wedge with a tip inside cell 3 (tip at x = 3 + delta / tilt = 3.37)
G['C'] = [S('C', mode=m, nf=nf, rule=r, delta=repr(0.37 * t), tilt=repr(t)) for t in (1e-12, 1e-11) for m, nf in (('abs', 7), ('abs', 5), ('ex', 5), ('ex', 7)) for r in (0, 1e-13)]
G['Cx'] = [S('Cx', mode='ex', delta=repr(f * t), tilt=repr(t)) for t in (1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-8, 1e-6) for f in (0.37, 0.36)]
# D: depth by the lattice origin
for L in range(7):
    G['D%d' % L] = [S('Di', mode=m, nf=7, org=o, L=L, delta='1e-10', tilt='1e-12') for m, o in (('abs', 'top'), ('ex', 'top'), ('loc', 'top'), ('loc', 'low'))] + \
                   [S('Dii', mode=m, nf=7, org=o, L=L, delta=repr(2 ** L * 1e-12), tilt='1e-14') for m, o in (('abs', 'top'), ('ex', 'top'), ('loc', 'top'), ('loc', 'low'))] + \
                   [S('Diii', mode=m, nf=7, org=o, L=L, delta='1e-12', tilt='1e-14') for m, o in (('abs', 'top'), ('ex', 'top'), ('loc', 'top'), ('loc', 'low'))]
# E: the lift's rows written with 1 - q in cells that hold the body's wall
G['E'] = [S('E', mode='abs', nf=7, lift='c', L=L, delta=d, tilt=t, rule=r) for L in (0, 6) for d, t in (('1e-12', '1e-14'), ('3.7e-13', '1e-12'), ('1e-10', '1e-12')) for r in (0, 1e-13)] + \
         [S('E', mode='ex', nf=7, lift='c', L=0, delta=d, tilt=t) for d, t in (('1e-12', '1e-14'), ('3.7e-13', '1e-12'), ('1e-10', '1e-12'), ('1e-3', '0'))] + [S('E', mode='ex', nf=7, lift='q', L=0, delta='1e-3', tilt='0')]
# F: control, planted loss of digits in one sliver cell's volume weights
G['F'] = [S('F', mode='ex', nf=7, delta=d, tilt=t, plant=[2, 3, e, sd]) for d, t in (('1e-12', '1e-14'), ('1e-15', '1e-17')) for e in (1e-10, 1e-6) for sd in range(1, 6)] + \
         [S('F', mode='ex', nf=7, delta=d, tilt=t) for d, t in (('1e-12', '1e-14'), ('1e-15', '1e-17'))]
# G: special poses in exact arithmetic
u = 2.0 ** -51      # the rounding step just under 4; sides at 1.25 and 4.75 (exact), so dl : -dr = 11 : 3 puts the tip exactly on the vertex (4, 4)
V = dict(mode='ex', delta='0', tilt='0', xl='5/4', xr='19/4')
G['G'] = [S('Gvert', dl=repr(22 * u * s), dr=repr(-6 * u * s), **V) for s in (1, 2 ** 11, 2 ** 20, 2 ** 30)] + \
         [S('Gnear', dl=repr((22 * s + e) * u), dr=repr(-6 * u * s), **V) for s in (2 ** 11, 2 ** 20, 2 ** 30) for e in (-1, 1)] + \
         [S('Gsub', mode='ex', delta=d, tilt='0') for d in ('1e-18', '1e-17', '1e-16', '4.5e-16', '9e-16')] + \
         [S('Gtip', mode='ex', delta=repr(0.37 * t), tilt=repr(t)) for t in (1e-3, 1e-4, 1e-5)] + \
         [S('Gtie', mode='ex', delta='0', tilt='0'), S('Gtie', mode='abs', delta='0', tilt='0'), S('Gref', mode='ex', delta='-1e-12', tilt='0'), S('Gref', mode='ex', delta='-1e-9', tilt='0')]
# ---- set 2 ----
ds = ['1e-9', '1e-10', '1e-11', '2e-12', '1e-12', '5e-13', '1e-13', '1e-15']
G['H'] = [S('H', mode='ex', nf=7, rex=1, delta=d, tilt=t) for t in ('0', '1e-14') for d in ds if float(d) > 2 * float(t)] + \
         [S('Hw', mode='ex', nf=7, rex=1, delta=repr(0.37 * t), tilt=repr(t)) for t in (1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15)] + \
         [S('Hc', mode='ex', nf=7, rex=1, lift='c', delta=d, tilt='1e-14') for d in ('1e-10', '1e-11', '1e-12', '1e-13')]
for md in ('abs', 'ex'):
    G['I' + md] = [S('I', mode=md, nf=7, lift='c', rowform='vol', delta=d, tilt=t) for t in ('0', '1e-14') for d in ds if float(d) > 2 * float(t)] + \
                  [S('Iw', mode=md, nf=7, lift='c', rowform='vol', delta=repr(0.37 * t), tilt=repr(t)) for t in (1e-10, 1e-11, 1e-12, 1e-13, 1e-14)] + \
                  [S('Iq', mode=md, nf=7, lift='q', rowform='vol', delta=d, tilt='1e-14') for d in ('1e-10', '1e-12')]
G['J'] = [S('J', mode=m, nf=nf, rule=rl, nsub=4, lift=lf, delta='3.7e-13', tilt='1e-12') for m, nf in (('abs', 7), ('abs', 5), ('ex', 5), ('ex', 7)) for lf in ('q', 'c') for rl in (0, 1e-13)] + \
         [S('Jv', mode=m, nf=7, rule=rl, nsub=4, lift='c', rowform='vol', delta='3.7e-13', tilt='1e-12') for m in ('abs', 'ex') for rl in (0, 1e-13)]
dk = ['1e-12', '1e-14', '1e-16', '1e-18', '1e-20', '1e-24', '1e-30']
for nm, kw in (('Kabs', dict(mode='abs')), ('Kex', dict(mode='ex')), ('Kexr', dict(mode='ex', rex=1)), ('Kexc', dict(mode='ex', lift='c')), ('Kvol', dict(mode='abs', lift='c', rowform='vol')), ('Kexrc', dict(mode='ex', rex=1, lift='c'))):
    G[nm] = [S(nm, nf=7, O=-4, delta=d, tilt=t, **kw) for d in dk for t in ('0', repr(float(d) / 100))]
for nm, kw in (('Kabsr', dict(mode='abs', rex=1)), ('Kabsrc', dict(mode='abs', rex=1, lift='c'))):
    G[nm] = [S(nm, nf=7, O=-4, delta=d, tilt=t, **kw) for d in dk for t in ('0', repr(float(d) / 100))]
G['Lr'] = [S('Lr', mode=md, nf=7, org='top', rex=1, lift=lf, L=L, delta=d, tilt=t) for md in ('abs', 'loc') for lf in ('q', 'c') for L in (0, 6) for d, t in (('1e-12', '1e-14'), ('1e-10', '1e-12'))]
if __name__ == '__main__':
    run(sys.argv[2], G[sys.argv[1]])
