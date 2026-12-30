j1	python -W ignore score3.py jo3/form3.py scenes3/box3-100.json scenes3/turn3-100.json cell=1 lift=1/10/.1 out=res.jsonl
j2	python -W ignore score3.py jo3/form3.py scenes3/box3-1000.json cell=1 lift=1/10/.1 out=res.jsonl
j3	python -W ignore score3.py jo3/form3.py scenes3/turn3-1000.json cell=1 lift=1/10/.1 out=res.jsonl
j4	python -W ignore score3.py jo3/form3.py scenes3/joined-16.json scenes3/joined-14.json cell=1 lift=1/10/.1 out=res.jsonl
s1	python -W ignore score3.py st3/form3.py scenes3/box3-100.json scenes3/turn3-100.json scenes3/box3-1000.json scenes3/turn3-1000.json cell=1 out=res.jsonl
s2	python -W ignore score3.py st3/form3.py scenes3/joined-16.json cell=1 lift=1/10/.1 out=res.jsonl
