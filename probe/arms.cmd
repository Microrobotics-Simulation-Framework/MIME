floor	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=1 out=res.jsonl
box	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json r8tst/scenes3/ball3.json cell=1 out=res.jsonl
ball1	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json cell=1 prec=1 out=res.jsonl
ball16	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json cell=1 prec=1 plift=1e-6 out=res.jsonl
box14	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=1 prec=1 plift=1e-4 out=res.jsonl
