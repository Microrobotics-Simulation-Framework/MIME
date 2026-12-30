q0	python -W ignore mov.py slow slow_q0.json dt=.05 own=1
q1	python -W ignore mov.py swim swim_q1.json dt=.05 own=1 n=4
q2	LIFT=1e-10 python -W ignore mov.py swim swim_q2.json dt=.05
q3	python -W ignore mov.py swim swim_q3.json dt=.05 pk=.6 ng=5 n=4
