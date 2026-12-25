js	python run.py js kind=plate len=0.9 t=0.02 h0=0.25 split=1 'L=1;2;3;4;5' Lface=1 Lall=1 seed=1 phi=0 'off=[0.074999999,0.0537];[0.075000001,0.0537]'
jw	python run.py jw kind=plate len=0.9 t=0.02 h0=0.25 split=1 lift=whole 'L=1;2;3;4;5' Lface=1 Lall=1 seed=1 phi=0 'off=[0.074999999,0.0537];[0.075000001,0.0537]'
jp	python run.py jp kind=plate len=0.9 t=0.02 h0=0.25 split=0 'L=1;2;3;4;5' Lface=1 Lall=1 seed=1 phi=0 'off=[0.074999999,0.0537];[0.075000001,0.0537]'
rj	python ref2.py refj kind=plate len=0.9 t=0.02 'h=[[0.08,0.004],[0.04,0.001]]'
