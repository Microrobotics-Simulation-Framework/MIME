u0	python -W ignore mov.py slow slow_u0.json dt=.05 form=lat && python -W ignore mov.py dense dense_u0.json dt=.05 form=lat
u1	DROP=1e-11 python -W ignore mov.py swim swim_u1a.json dt=.05 n=5 && python -W ignore mov.py swim swim_u1b.json dt=.05 form=lat
