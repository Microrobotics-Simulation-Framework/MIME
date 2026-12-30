tilt	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3.json cell=1 out=res.jsonl
tiltb	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json r8tst/scenes3/box3.json cell=1 bend=1 out=res.jsonl
tiltg	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json cell=1 gap=2 out=res.jsonl
tiltng	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json cell=1 ng=6 out=res.jsonl
box	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/ball3.json cell=1 lift=1/10/.1 out=res.jsonl
ball1	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json cell=1 prec=1 out=res.jsonl
box1	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=1 prec=1 plift=1e-6 out=res.jsonl
ball3p	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json cell=1 prec=3 out=res.jsonl
ball100	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=1 out=res.jsonl
box100	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json cell=1 out=res.jsonl
turn100	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=1 out=res.jsonl
block	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json cell=1 out=res.jsonl
