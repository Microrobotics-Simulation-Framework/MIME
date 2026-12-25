g_H	python scase.py g_H case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.5 H=.05
g_h	python scase.py g_h case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.25 H=.1
g_hH	python scase.py g_hH case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.25 H=.05
g_q	python scase.py g_q case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=5 ex=1 h=.125 H=.1
g_r	python scase.py g_r case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=5 ex=1 h=.5 H=.1 ring=.6
g_m	python scase.py g_m case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.1 T=8 ex=1 h=.5 H=.1
g_mh	python scase.py g_mh case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.1 T=8 ex=1 h=.25 H=.1
g_v	python scase.py g_v case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.5 H=.1 vac=1
g_vH	python scase.py g_vH case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.5 H=.05 vac=1
gb	python scase.py gb case=tail a=2 b=.3 w=1 G=66 rhob=1.67 sw=.05 dt=.04 mu=.01 T=8 ex=1 h=.5 H=.1
gr	python fref.py gr.json case=tail a=2 b=.1 w=1 G=600 rhob=5 sw=.05 dt=.04 mu=.1 T=8 ratio=1e4 hf=.06 amax=.1,case=tail a=2 b=.3 w=1 G=66 rhob=1.67 sw=.05 dt=.04 mu=.01 T=8 ratio=1e4 hf=.06 amax=.1
