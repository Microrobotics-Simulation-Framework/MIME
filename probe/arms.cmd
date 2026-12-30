ball100t	python r8tst/score3.py form3.py r8tst/scenes3/ball3-100.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
floor23	python r8tst/score3.py form3.py r8tst/scenes3/floor3.json cell=.67 out=res.jsonl
floort23	python r8tst/score3.py form3.py r8tst/scenes3/floor3-tilt.json cell=.67 out=res.jsonl
bar	python bar3.py [[4.23956723e-02,-4.83819620e-05,-1.66992743e-04],[-4.83819620e-05,4.53788726e-02,7.73232250e-06],[-1.66992743e-04,7.73232250e-06,1.07103288e-02]] 1
steps	python r8tst/score3.py form3.py r8tst/scenes3/block-100-0.35-0.json r8tst/scenes3/box3.json cell=1/.67 prec=1 plift=1e-6 out=res.jsonl
fault	python r8tst/score3.py form3.py r8tst/scenes3/floor3-ball.json r8tst/scenes3/floor3.json cell=1 fault=1 gauge=1 out=res.jsonl
