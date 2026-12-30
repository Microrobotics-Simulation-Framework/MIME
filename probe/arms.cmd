j1	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-12.json cell=1 lift=1/10 out=res.jsonl
j2	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-14.json cell=1 lift=1/10 out=res.jsonl
j3	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-16.json cell=1 lift=1/10 out=res.jsonl
p1	python -W ignore score3.py form3.py scenes3/ball3.json cell=.67 lift=1/10 out=res.jsonl
p2	python -W ignore score3.py form3.py scenes3/tilt3.json cell=.67 lift=1/10 out=res.jsonl
p3	python -W ignore score3.py form3.py scenes3/floor3-ball.json cell=.67 lift=1/10 out=res.jsonl
p4	python -W ignore score3.py form3.py scenes3/floor3-tilt.json cell=.67 lift=1/10 out=res.jsonl
p5	python -W ignore score3.py form3.py scenes3/ball3-100.json cell=.67 lift=1/10 out=res.jsonl
