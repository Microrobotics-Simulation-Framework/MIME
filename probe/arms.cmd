g1	python -W ignore score3.py form3.py scenes3/ball3.json scenes3/ball3-100.json cell=1 lift=1/10 out=res.jsonl
g2	python -W ignore score3.py form3.py scenes3/box3.json scenes3/tilt3.json cell=1 lift=1/10 out=res.jsonl
g3	python -W ignore score3.py form3.py scenes3/floor3.json scenes3/floor3-ball.json cell=1 lift=1/10 out=res.jsonl
g4	python -W ignore score3.py form3.py scenes3/floor3-tilt.json scenes3/block-100-0.35-0.json cell=1 lift=1/10 out=res.jsonl
g5	python -W ignore score3.py form3.py scenes3/ball3-dense.json scenes3/box3-dense.json cell=1 lift=1/10 out=res.jsonl
g6	python -W ignore score3.py form3.py scenes3/tilt3-dense.json scenes3/cant-10000-0.json cell=1 lift=1/10 out=res.jsonl
g7	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-100.json ref8/scenes3/turn3-100.json cell=1 lift=1/10 out=res.jsonl
g8	python -W ignore ref8/score3.py form3.py ref8/scenes3/box3-1000.json ref8/scenes3/turn3-1000.json cell=1 lift=1/10 out=res.jsonl
g9	python -W ignore score3.py form3.py scenes3/ball3-1000.json cell=1 lift=1/10 out=res.jsonl
g10	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-None-0.json cell=1 lift=1/10 out=res.jsonl
g11	python -W ignore score3.py form3.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=1 lift=1/10 out=res.jsonl
g12	python -W ignore score3.py form3.py scenes3/press-100-0.1-0.json cell=1 lift=1/10 out=res.jsonl
g13	python -W ignore score3.py form3.py scenes3/press-100-0.03-0.json cell=1 lift=1/10 out=res.jsonl
g14	python -W ignore ref8/score3.py form3.py ref8/scenes3/joined-12.json ref8/scenes3/joined-14.json ref8/scenes3/joined-16.json cell=1 lift=1/10 out=res.jsonl
