aa0	python -W ignore mov.py dense dense_aa0.json dt=.05 form=lat nodes=17,29 n=14
aa1	DROP=1e-11 python -W ignore mov.py dense dense_aa1.json dt=.05 n=16
aa2	python -W ignore mov.py slow slow_aa2.json dt=.05 form=lat nodes=17,29 n=16
