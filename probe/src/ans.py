"""ans.py A,B,C ID ARGS..: the answer with other point counts a direction (d3.py unchanged)"""
import sys, runpy, geom
o = tuple(int(i) for i in sys.argv[1].split(',')); d = list(geom.Rig.__init__.__defaults__); d[-1] = o; geom.Rig.__init__.__defaults__ = tuple(d); sys.argv = ['d3.py'] + sys.argv[2:]; runpy.run_path('d3.py', run_name='__main__')
