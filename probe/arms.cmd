r11jb-va-rb1-f-rm	mkdir -p out ; timeout 3400 python ref.py rB1 FLAGSHIP dt=.0125 f=.7 out=R_rB1_FLAGSHIP_m
r11jb-va-rb1-h-ra	mkdir -p out ; timeout 3400 python ref.py rB1 HARD dt=.003125 out=R_rB1_HARD_a
r11jb-va-rb1-h-rb	mkdir -p out ; timeout 3400 python ref.py rB1 HARD dt=.0015625 out=R_rB1_HARD_b
r11jb-va-rb1-h-rm	mkdir -p out ; timeout 3400 python ref.py rB1 HARD dt=.003125 f=.7 out=R_rB1_HARD_m
