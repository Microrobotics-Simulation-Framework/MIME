s1	python -W ignore score3.py st3/form3.py scenes3/box3-100.json scenes3/turn3-100.json scenes3/box3-1000.json scenes3/turn3-1000.json cell=1 out=res.jsonl
s2	python -W ignore score3.py st3/form3.py scenes3/joined-16.json cell=1 lift=1/10/.1 out=res.jsonl
s3	python -W ignore score3.py st3/form3.py scenes3/joined-12.json scenes3/joined-14.json scenes3/joined-20.json scenes3/ball3-1000.json scenes3/ball3-dense.json scenes3/box3-dense.json scenes3/tilt3-dense.json cell=1 out=res.jsonl
