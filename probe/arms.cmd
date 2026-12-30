f1	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-ball.json cell=1 out=res.jsonl
f6	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json cell=1 ng=6 out=res.jsonl
f1g	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json cell=1 gap=0 out=res.jsonl
box	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json cell=1 out=res.jsonl
ball1000	python r8tst/score3.py form3.py r8tst/scenes3/ball3-1000.json cell=1 prec=1 plift=1e-6 out=res.jsonl
est	python est3.py
bar	python bar3.py [[0.020656868,-3.8093e-05,-0.000302784],[-3.8093e-05,0.020496773,1.6991e-05],[-0.000302784,1.6991e-05,0.009336528]] 1
nfree	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/tilt3.json r8tst/scenes3/floor3-tilt.json cell=1 fault=1 out=res.jsonl
nbox23	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=.67 fault=1 out=res.jsonl
nturn	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=1 fault=1 out=res.jsonl
nblock	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json cell=1 fault=1 out=res.jsonl
nogrd	python r8tst/score3.py form3.py r8tst/scenes3/floor3-ball.json r8tst/scenes3/ball3.json cell=1 gauge=0 out=res.jsonl
