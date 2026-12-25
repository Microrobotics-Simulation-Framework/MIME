a_rub_05_1	python sweep.py a_rub_05_1.json "nu=.3 mu=.05 rho_s=1 steps=300 budget=2500"
w_rub	python sweep.py w_rub.json "nu=.3 V=0 W=0 E=0 Om=1 steps=300 budget=1600" "nu=.3 V=0 W=0 E=0 Om=2 steps=300 budget=1600"
g_rub_01	python sweep.py g_rub_01.json "nu=.3 V=0 W=1 E=0 Om=0 wide=.3 ox=4.9 oy=.6 T=2 h=1" "nu=.3 V=0 W=1 E=0 Om=0 wide=.3 ox=4.9 oy=.6 T=2 h=.5"
t_H2_r1	python sweep.py t_H2_r1.json "case=T H=2 dt=.02 T=2 rigid=1 budget=3000"
y_0	python steps.py y_0.json 1 .3 1 1.5 .04
