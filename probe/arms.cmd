wball	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/box3.json r8tst/scenes3/floor3.json cell=1 W=2 wl=2 out=res.jsonl
wball100	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=1 W=2 wl=2 out=res.jsonl
wbox100	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json r8tst/scenes3/turn3-100.json cell=1 W=2 wl=2 out=res.jsonl
wball100n	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=1 W=2 out=res.jsonl
wblock	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json cell=1 W=2 wl=2 out=res.jsonl
ball100	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=1 out=res.jsonl
box100	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json cell=1 out=res.jsonl
turn100	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=1 out=res.jsonl
tilt	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json r8tst/scenes3/floor3-ball.json r8tst/scenes3/tilt3.json cell=1 out=res.jsonl
lbox	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=1 lift=1/10/.1 out=res.jsonl
lfloor	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json r8tst/scenes3/floor3.json cell=1 lift=1/10/.1 out=res.jsonl
box23	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
tilt23	python r8tst/score3.py form3.py r8tst/scenes3/tilt3.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
ball23	python r8tst/score3.py form3.py r8tst/scenes3/ball3.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
floor23	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
tdense	python r8tst/score3.py form3.py r8tst/scenes3/tilt3-dense.json cell=1 out=res.jsonl
bdense	python r8tst/score3.py form3.py r8tst/scenes3/box3-dense.json cell=1 out=res.jsonl
bend	python r8tst/score3.py form3.py r8tst/scenes3/box3.json r8tst/scenes3/floor3-tilt.json cell=1 bend=1 out=res.jsonl
box1	python r8tst/score3.py form3.py r8tst/scenes3/box3.json cell=1 prec=1 plift=1e-6 out=res.jsonl
