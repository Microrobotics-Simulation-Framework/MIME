box	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json cell=1 lift=1/10/.1 out=res.jsonl
boxng	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=1 ng=5 out=res.jsonl
boxfault	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=1 fault=1 out=res.jsonl
floor	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=1 out=res.jsonl
box23	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=.67 out=res.jsonl
tilt23	python r8tst/score3.py form3.py r8tst/scenes3/tilt3.json cell=.67 out=res.jsonl
ball100	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=1 out=res.jsonl
box100	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json cell=1 out=res.jsonl
turn100	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=1 out=res.jsonl
block	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json cell=1 out=res.jsonl
