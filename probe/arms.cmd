r8rnd-m00	python run.py tinyturn-1000-a b_0.json T=.2 start=soft again=0 shape=p0_0 && python run.py tinyturn-1000-a b_0r.json T=.2 start=soft again=0 shape=p0_0 begin=b_0_state1.npz
r8rnd-m04	python run.py tinyturn-1000-a b_4.json T=.2 start=soft again=0 shape=p0_0 skew=.4
r8rnd-mp0	python run.py tinyturn-1000-a p_0.json T=.2 start=soft again=0 shape=p50_3
r8rnd-mp4	python run.py tinyturn-1000-a p_4.json T=.2 start=soft again=0 shape=p50_3 skew=.4
r8rnd-mq0	python run.py tinyturn-1000-a q_0.json T=.2 start=soft again=0 shape=q4_16
r8rnd-mq4	python run.py tinyturn-1000-a q_4.json T=.2 start=soft again=0 shape=q4_16 skew=.4
r8rnd-me0	python run.py tinyturn-1000-a e_0.json T=.2 start=soft again=0 shape=q2_16
