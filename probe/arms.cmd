t01a	mkdir -p out && python run.py t_ball_01 4:2/3:1 6:2/3:1 8:2/3:1
t01b	mkdir -p out && TAG=fine_ python run.py t_ball_01 4:1.4/3:1 6:1.4/3:1 4:1/3:1 5:1/3:1 6:1/3:1
t003a	mkdir -p out && python run.py t_ball_003 4:2/3:1 6:2/3:1 8:2/3:1
t003b	mkdir -p out && TAG=fine_ python run.py t_ball_003 4:1.4/3:1 6:1.4/3:1 4:1/3:1 5:1/3:1 6:1/3:1
t001a	mkdir -p out && python run.py t_ball_001 4:2/3:1 6:2/3:1 8:2/3:1
t001b	mkdir -p out && TAG=fine_ python run.py t_ball_001 4:1.4/3:1 6:1.4/3:1 4:1/3:1 5:1/3:1 6:1/3:1
ctl	mkdir -p out && TAG=turn_ CAVTURN=1 python run.py c_ball_001 4:2/3:1 6:2/3:1 8:2/3:1 && TAG=same_ python run.py c_ball_001 4:2/3:1 6:2/3:1
