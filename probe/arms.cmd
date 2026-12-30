free	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json cell=1 out=res.jsonl
floors	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=1 out=res.jsonl
dense	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json r8tst/scenes3/box3-100.json r8tst/scenes3/turn3-100.json cell=1 out=res.jsonl
box1000	python r8ref/score3.py form3.py r8ref/scenes3/box3-1000.json cell=1 out=res.jsonl
turn1000	python r8ref/score3.py form3.py r8ref/scenes3/turn3-1000.json cell=1 out=res.jsonl
soft	python r8ref/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json r8ref/scenes3/block-1.json r8ref/scenes3/low-11.json cell=1 out=res.jsonl
sheet	python r8tst/score3.py form3.py r8tst/scenes3/sheet-100-0.1-3.0-None-0.json cell=1 out=res.jsonl
sheetf	python r8tst/score3.py form3.py r8tst/scenes3/sheet-100-0.1-3.0-0.1-0.json cell=1 out=res.jsonl
turn23	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=.67 out=res.jsonl
est	python est3.py
