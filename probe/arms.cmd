v0	python -W ignore mov.py dense dense_v0.json dt=.025 form=lat
v1	python -W ignore mov.py slow slow_v1.json dt=.025 form=lat && python -W ignore mov.py mid mid_v1.json dt=.05 form=lat
v3	python -W ignore mov.py pair pair_v3.json dt=.05 form=lat && python -W ignore mov.py pair_dense pair_dense_v3.json dt=.05 form=lat
