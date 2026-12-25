"""same.py CASE L dset.py: dset.py --mode same on a rig of cas.py"""
import sys, runpy, casesl, cas
old = casesl.case
def case(k):
    if k[0] not in 'pqy': return old(k)
    n, L = k.rsplit('L', 1); return dict(cas.case(n), L=int(L), gap=0.)
casesl.case = case; k, L, script = sys.argv[1:]; sys.argv = ['dset.py', k + 'L' + L, '--mode', 'same', '--out', 'out/same_%s_L%s.json' % (k, L)]; runpy.run_path(script, run_name='__main__')
