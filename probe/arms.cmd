r11jb-wa-rb2-h-ra	mkdir -p out ; timeout 3400 python ref.py rB2 HARD dt=.003125 out=R_rB2_HARD_a
r11jb-wa-rb2-h-rb	mkdir -p out ; timeout 3400 python ref.py rB2 HARD dt=.0015625 out=R_rB2_HARD_b
r11jb-wa-rb2-h-rm	mkdir -p out ; timeout 3400 python ref.py rB2 HARD dt=.003125 f=.7 out=R_rB2_HARD_m
