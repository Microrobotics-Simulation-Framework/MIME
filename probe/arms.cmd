z1	python -W ignore score3.py form3.py scenes3/box3.json cell=.67 lift=1/10 out=res.jsonl
z2	python -W ignore score3.py form3.py scenes3/tilt3.json cell=.67 lift=1/10 out=res.jsonl
z3	python -W ignore score3.py form3.py scenes3/ball3-100.json cell=.67 lift=1/10 out=res.jsonl
z4	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-100.json cell=.67 lift=1/10 out=res.jsonl
z5	python -W ignore score3.py form3.py scenes3/block-100-0.35-0.json cell=.67 lift=1/10 out=res.jsonl
z6	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-12.json cell=.67 lift=1/10 out=res.jsonl
