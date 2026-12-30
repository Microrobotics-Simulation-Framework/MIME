k_s9	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=0 h=.9 tag=k_s9
k_f0	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=0 h=.6667 tag=k_f0
k_f3	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=3 h=.6667 tag=k_f3
k_t	python -W ignore score3.py fc3d.py scenes3/sheet-10000-0.1-3.0-0.1-0.json cell=1 lift=1 count=0 out=res.jsonl && python -W ignore score3.py fc3d.py scenes3/sheet-10000-0.1-3.0-0.1-0.json cell=1 lift=1 count=0 under=3 out=res.jsonl
k_c	python -W ignore score3.py fc3d.py scenes3/cant-10000-0.json cell=1 lift=1 count=0 out=res.jsonl && python -W ignore score3.py fc3d.py scenes3/cant-10000-0.json cell=1 lift=1 count=0 under=3 out=res.jsonl
