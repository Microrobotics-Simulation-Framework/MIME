t2	python -W ignore score3.py form3.py scenes3/tilt3.json cell=.67 lift=1/10/.1 out=res.jsonl
t3	python -W ignore score3.py form3.py scenes3/box3.json cell=.67 lift=1/10/.1 out=res.jsonl
t7	python -W ignore score3.py form3.py scenes3/ball3-100.json cell=.67 lift=1/10/.1 out=res.jsonl
t9	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-100.json cell=.67 lift=1/10/.1 out=res.jsonl
t12	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-16.json cell=.67 lift=1/10/.1 out=res.jsonl
