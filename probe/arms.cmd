r8rnd-k4	python run.py tiny-1000-a s_4.json T=.5 start=soft again=1 shape=p0_0 skew=.4
r8rnd-u4	python run.py tinyturn-1000-a bf_4.json T=.2 start=soft again=0 lm=.025 shape=p0_0 skew=.4 && python run.py tinyturn-1000-a bg_4.json T=.3 dt=.025 lm=.025 start=soft again=0 shape=p0_0 skew=.4 begin=bf_4_state2.npz
r8rnd-w4	python run.py tiny-1000-a sf_4.json T=.2 start=soft again=0 lm=.025 shape=p0_0 skew=.4 && python run.py tiny-1000-a sg_4.json T=.275 dt=.025 lm=.025 start=soft again=0 shape=p0_0 skew=.4 begin=sf_4_state2.npz
