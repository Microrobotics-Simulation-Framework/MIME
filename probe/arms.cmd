p0	python -W ignore mov.py slow slow_p0.json dt=.05
p1	python -W ignore mov.py slow slow_p1.json dt=.05 pk=.6 ng=5
p2	LIFT=1e-10 python -W ignore mov.py slow slow_p2.json dt=.05
p3	python -W ignore mov.py swim swim_p3.json dt=.025
p4	python -W ignore mov.py swim swim_p4.json dt=.05
