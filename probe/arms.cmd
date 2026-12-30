a1	python -W ignore score3.py form3.py scenes3/tilt3-dense.json cell=.67 lift=1 out=res.jsonl
a2	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-100.json cell=.67 lift=1 out=res.jsonl
a3	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=.67 lift=1 out=res.jsonl
a4	python -W ignore score3.py form3.py scenes3/box3-dense.json cell=.67 lift=1 out=res.jsonl
a5	python -W ignore score3.py form3.py scenes3/box3.json cell=.67 lift=1/10 out=res.jsonl
a6	python -W ignore score3.py form3.py scenes3/tilt3.json scenes3/floor3-tilt.json scenes3/block-100-0.35-0.json cell=1 lift=1/10/100 out=res.jsonl
a7	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-0.1-0.json scenes3/ball3-100.json cell=1 lift=1/10/100 out=res.jsonl
