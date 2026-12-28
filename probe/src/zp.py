"""runs a script with the frozen second form at 14/10/9 points: python zp.py SCRIPT ARGS"""
import sys, runpy, zpot_space
zpot_space.OPT.update(nq=14, nqo=10, nlow=9); print('points', [zpot_space.OPT[k] for k in ('nq', 'nqo', 'nlow')], flush=True)
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
