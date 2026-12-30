stepsa	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/block-100-0.35-0.json cell=1/.67 prec=1 plift=1e-5 out=res.jsonl
stepsb	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/block-100-0.35-0.json cell=1 prec=1 plift=1e-4 out=res.jsonl
turn1000	python r8ref/score3.py form3.py r8ref/scenes3/turn3-1000.json cell=1 prec=1 plift=1e-5 out=res.jsonl
ball1000	python r8tst/score3.py form3.py r8tst/scenes3/ball3-1000.json cell=1 prec=1 plift=1e-5 out=res.jsonl
box100	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json r8tst/scenes3/box3-dense.json cell=1 out=res.jsonl
lift	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/floor3.json r8tst/scenes3/block-100-0.35-0.json cell=1 lift=1/10/.1 out=res.jsonl
tilt23	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/tilt3.json r8tst/scenes3/floor3-tilt.json cell=.67 out=res.jsonl
fault	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=1 fault=1 out=res.jsonl
nogrd	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/floor3-ball.json r8tst/scenes3/floor3.json cell=1 gauge=0 out=res.jsonl
est	python est3.py
