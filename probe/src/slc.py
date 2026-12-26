"""slopes of the first code with the price at strength C: python slc.py C o.jsonl P JOBS"""
import sys, runpy, pg
pg.C = float(sys.argv[1]); sys.argv = ['sl.py']+sys.argv[2:]; runpy.run_path('sl.py', run_name='__main__')
