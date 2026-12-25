"""python job.py OUT SET I N: every N-th job of a set from the I-th on; one JSON line a solve"""
import sys, json, time, traceback, resource
POSE = [(.21, .37, .3), (.702832, .617203, .846583)]
FILM = ['disc1', 'disc0.1', 'disc0.01', 'disc0.001', 'ellipse', 'two', 'three', 'wavy']
SHARP = ['box', 'fin1', 'fin0.3', 'fin0.1']
def J(form, name, h, arm='', pose=0, **k): return dict(form=form, name=name, h=h, arm=arm, pose=pose, kw=k)
WIN = dict(box=dict(levels=12, r0=4.), fin1=dict(levels=12, r0=6.), **{'fin0.3': dict(levels=12, r0=6.), 'fin0.1': dict(levels=12, r0=6.)})


def smoke():
    o = []
    for n in FILM + ['ring0.1']: o += [J('film', n, 2.), J('pot', n, 2., count=1)]
    o += [J('present', 'swell', 2., count=1), J('pot', 'swell', 2., count=1)]
    for n in SHARP: o += [J('present', n, 2., count=1), J('present', n, 2., 'corner', **WIN[n]), J('pot', n, 2., count=1), J('pot', n, 2., 'corner', count=1, **WIN[n]), J('present', n, 2., 'strip', strip=3., levels=2), J('pot', n, 2., 'strip', strip=3., levels=2, count=1)]
    return o + [J('pot', 'box', 2., 'wedge', sing=2, rho_w=8., count=1)]


SETS = dict(smoke=smoke)
if __name__ == '__main__':
    import present, potential
    from jobs import SETS as S2
    SETS.update(S2); out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in SETS[name]()[i::n]:
        t = time.time(); r = dict(j); f = dict(film=present.film, present=present.solve, pot=potential.solve)[j['form']]
        try: r.update(f(j['name'], POSE[j['pose']], h=j['h'], **j['kw']))
        except Exception as e_: r.update(error=repr(e_)[:200], tb=traceback.format_exc(limit=-3)[-600:])
        r['wall'] = round(time.time() - t, 1); r['peak'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); open(out, 'a').write(json.dumps(r) + '\n')
        print(j, {k: ['%.6g' % v[a][a] for a in (0, 1, 2)] for k, v in r.get('R', {}).items()}, {k: r.get(k) for k in ('unknowns', 'rows', 'points', 'area', 'it8', 'cond', 'wall', 'peak', 'error', 'tb') if k in r}, flush=True)
