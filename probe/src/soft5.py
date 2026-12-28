"""python soft5.py OUT case=stf_SEED ... : soft4.py unchanged, with the fresh scenes' bodies and loads"""
import sys, softcase as C, soft4, march, laws, runs
if __name__ == '__main__':
    kw = dict(z.split('=', 1) for z in sys.argv[2:]); z = C.scene(kw['case']); soft4.CASE[kw['case']] = (z['c'], 2*z['h'][0], 2*z['h'][1], z['G']); soft4.load = lambda case: lambda B, t: C.push(z, B, t); kw.setdefault('T', str(z['T'])); soft4.main(sys.argv[1], kw)
