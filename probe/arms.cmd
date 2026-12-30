box1000	python r8ref/score3.py form3.py r8ref/scenes3/box3-1000.json cell=1 prec=1 plift=1e-6 out=res.jsonl
turn1000	python r8ref/score3.py form3.py r8ref/scenes3/turn3-1000.json cell=1 prec=1 plift=1e-6 out=res.jsonl
ball1000	python r8tst/score3.py form3.py r8tst/scenes3/ball3-1000.json cell=1 prec=1 plift=1e-6 out=res.jsonl
box100t	python r8tst/score3.py form3.py r8tst/scenes3/box3-100.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
turn100t	python r8tst/score3.py form3.py r8tst/scenes3/turn3-100.json cell=.67 prec=1 plift=1e-6 out=res.jsonl
bar	python bar3.py [[4.23956723e-02,-4.83819620e-05,-1.66992743e-04],[-4.83819620e-05,4.53788726e-02,7.73232250e-06],[-1.66992743e-04,7.73232250e-06,1.07103288e-02]] 1
