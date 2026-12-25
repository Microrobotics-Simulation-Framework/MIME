f32cf	python arms.py out.json f32 kind=cf F=1,100 n=20 eps=1e-4,3.74e-8
cyc_20	python arms.py out.json cycle F=100 n=20 N=20 eps=3.74e-8,0
cyc_df	python arms.py out.json cycle kind=df F=100 n=20 N=80
cyc_cf	python arms.py out.json cycle kind=cf F=100 n=20 N=80
sm_dd	python arms.py out.json smooth kind=dd
sm_df	python arms.py out.json smooth kind=df
sm_cf	python arms.py out.json smooth kind=cf
cnt_0	python arms.py out.json count F=0.01,1,10,100 n=8,20 eps=3.74e-8 mu=1.3e-4,1.3,1.3e2
cnt_1	python arms.py out.json count F=0.01,1,10,100 n=8,20 eps=3.74e-2 mu=1.3e-4,1.3,1.3e2
cnt_df	python arms.py out.json count kind=df F=0.01,1,10,100 n=20 eps=3.74e-2 mu=1.3e-4,1.3,1.3e2
film_1p3e2	python arms.py out.json film F=1,30 mu=1.3e2 N=150
film_1p3e4	python arms.py out.json film F=1,30 mu=1.3e4 N=150
cyc_320	python arms.py out.json cycle F=100 n=8 N=320
