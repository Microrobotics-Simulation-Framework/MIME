s0	DROP=1e-14 python -W ignore mov.py swim swim_s0.json dt=.05 && DROP=1e-14 python -W ignore mov.py slow slow_s0.json dt=.05
s1	DROP=1e-11 python -W ignore mov.py swim swim_s1.json dt=.05 && DROP=1e-11 python -W ignore mov.py slow slow_s1.json dt=.05
s2	DROP=1e-11 python -W ignore mov.py swim swim_s2.json dt=.025
