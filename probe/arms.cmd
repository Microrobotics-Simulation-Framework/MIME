m1	python -W ignore score3.py form3.py scenes3/ball3.json scenes3/ball3-100.json cell=1 lift=1/10/.1 out=res.jsonl
m2	python -W ignore score3.py form3.py scenes3/box3.json cell=1 lift=1/10/.1 out=res.jsonl
m3	python -W ignore score3.py form3.py scenes3/tilt3.json cell=1 lift=1/10/.1 out=res.jsonl
m4	python -W ignore score3.py form3.py scenes3/floor3.json cell=1 lift=1/10/.1 out=res.jsonl
m5	python -W ignore score3.py form3.py scenes3/floor3-tilt.json cell=1 lift=1/10/.1 out=res.jsonl
m6	python -W ignore score3.py form3.py scenes3/floor3-ball.json cell=1 lift=1/10/.1 out=res.jsonl
m7	python -W ignore score3.py form3.py scenes3/ball3-dense.json scenes3/box3-dense.json cell=1 lift=1/10/.1 out=res.jsonl
m8	python -W ignore score3.py form3.py scenes3/tilt3-dense.json cell=1 lift=1/10/.1 out=res.jsonl
m9	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-100.json ref8/scenes3/turn3-100.json cell=1 lift=1/10/.1 out=res.jsonl
m10	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-1000.json ref8/scenes3/turn3-1000.json cell=1 lift=1/10/.1 out=res.jsonl
m11	python -W ignore score3.py form3.py scenes3/ball3-1000.json cell=1 lift=1/10/.1 out=res.jsonl
m12	python -W ignore score3.py form3.py scenes3/block-100-0.35-0.json cell=1 lift=1/10/.1 out=res.jsonl
m13	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-None-0.json cell=1 lift=1/10/.1 out=res.jsonl
m14	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=1 lift=1/10/.1 out=res.jsonl
m15	python -W ignore score3.py form3.py scenes3/press-100-0.1-0.json cell=1 lift=1/10/.1 out=res.jsonl
m16	python -W ignore score3.py form3.py scenes3/press-100-0.03-0.json cell=1 lift=1/10/.1 out=res.jsonl
