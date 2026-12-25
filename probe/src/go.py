"""earlier scenarios with the new rule: python go.py uni|old OUT key=val,... ; python go.py scen OUT NAME key=val,..."""
import sys, importlib, runpy, spin, lev
m = sys.argv.pop(1); lev.Lev = spin.Spin; sys.argv[0] = m+'.py'; runpy.run_path(m+'.py', run_name='__main__')
