free	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json cell=1 out=res.jsonl
floors	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=1 out=res.jsonl
turn100	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json r8tst/scenes3/ball3-100.json cell=1 out=res.jsonl
turn100e	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=1 bmin=.125 prec=1 plift=1e-5 out=res.jsonl
box1000	python r8ref/score3.py form3.py r8ref/scenes3/box3-1000.json cell=1 prec=1 plift=1e-5 out=res.jsonl
block	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json cell=1 out=res.jsonl
box23	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=.67 out=res.jsonl
turn23	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=.67 prec=1 plift=1e-5 out=res.jsonl
sheet	python r8tst/score3.py form3.py r8tst/scenes3/sheet-100-0.1-3.0-None-0.json cell=1 prec=1 plift=1e-5 out=res.jsonl
