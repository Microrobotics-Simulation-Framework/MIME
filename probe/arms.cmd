a	python flow2.py out.json scene=lea dt=.1 T=.2
b	python runs.py out.json body=rigid T=.2 tol=1e-5
c	python runs.py out.json m=100 T=.1 tol=1e-5
d	python sub.py out.json dt=.1 T=.2
e	python sub.py out.json dt=.1 T=.2 rule=middle
