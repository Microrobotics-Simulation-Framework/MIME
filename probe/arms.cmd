z0	python -W ignore mov.py slow slow_z0.json dt=.05 form=lat
z1	python -W ignore mov.py mid mid_z1.json dt=.05 form=lat
z2	python -W ignore mov.py mid mid_z2.json dt=.05 form=lat fault=1 n=12
z3	python -W ignore mov.py dense dense_z3.json dt=.05 form=lat
