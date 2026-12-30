free23	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json cell=.67 out=res.jsonl
floor23	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=.67 out=res.jsonl
soft23	python r8ref/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json r8ref/scenes3/block-1.json cell=.67 out=res.jsonl
ball100t	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=.67 out=res.jsonl
box100t	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json cell=.67 out=res.jsonl
ball1000	python r8tst/score3.py form3.py r8tst/scenes3/ball3-1000.json r8tst/scenes3/box3-dense.json cell=1 out=res.jsonl
lift	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/floor3.json r8tst/scenes3/block-100-0.35-0.json cell=1 lift=10/.1 out=res.jsonl
steps	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/block-100-0.35-0.json cell=1/.67 prec=1 out=res.jsonl
fault	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=1 fault=1 out=res.jsonl
nogrd	python r8tst/score3.py form3.py r8tst/scenes3/floor3-ball.json r8tst/scenes3/floor3.json cell=1 gauge=0 out=res.jsonl
pressg0	python r8tst/score3.py form3.py r8tst/scenes3/press-100-0.1-0.json cell=1 gap=0 out=res.jsonl
