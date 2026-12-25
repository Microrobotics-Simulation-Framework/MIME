f1_0	python film.py f1_0.json 3 .5
f1_1	python film.py f1_1.json 3 .25
f1_2	python film.py f1_2.json 3 .125
f1_3	python film.py f1_3.json 3 .0625
f2_0	python film2.py f2_0.json 2 .5 .35
f2_1	python film2.py f2_1.json 2 .25 .35
f2_2	python film2.py f2_2.json 2 .125 .35
p_rub_a	python two.py p_rub_a.json "soft=1 V=1 g=.2 H=.5 steps=100 budget=1500" "soft=1 V=1 g=.05 H=.5 steps=100 budget=1500"
p_rub_s	python two.py p_rub_s.json "soft=1 W=1 g=.2 H=.5 steps=100 budget=1500" "soft=1 W=1 g=.05 H=.5 steps=100 budget=1500"
p_rub_c	python two.py p_rub_c.json "soft=1 O1=1 O2=1 g=.2 H=.5 steps=100 budget=1500" "soft=1 O1=1 O2=1 g=.05 H=.5 steps=100 budget=1500"
p_rub_o	python two.py p_rub_o.json "soft=1 O1=1 O2=-1 g=.2 H=.5 steps=100 budget=1500" "soft=1 O1=1 O2=-1 g=.05 H=.5 steps=100 budget=1500"
p_inc_a	python two.py p_inc_a.json "nu=.4999 V=1 g=.2 H=.5 steps=100 budget=1500" "nu=.4999 V=1 g=.05 H=.5 steps=100 budget=1500"
p_inc_s	python two.py p_inc_s.json "nu=.4999 W=1 g=.2 H=.5 steps=100 budget=1500" "nu=.4999 W=1 g=.05 H=.5 steps=100 budget=1500"
p_inc_c	python two.py p_inc_c.json "nu=.4999 O1=1 O2=1 g=.2 H=.5 steps=100 budget=1500" "nu=.4999 O1=1 O2=1 g=.05 H=.5 steps=100 budget=1500"
p_inc_o	python two.py p_inc_o.json "nu=.4999 O1=1 O2=-1 g=.2 H=.5 steps=100 budget=1500" "nu=.4999 O1=1 O2=-1 g=.05 H=.5 steps=100 budget=1500"
p_rig_a	python two.py p_rig_a.json "soft=0 V=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 V=1 g=.05 H=.5 steps=100 budget=1500"
p_rig_s	python two.py p_rig_s.json "soft=0 W=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 W=1 g=.05 H=.5 steps=100 budget=1500"
p_rig_c	python two.py p_rig_c.json "soft=0 O1=1 O2=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 O1=1 O2=1 g=.05 H=.5 steps=100 budget=1500"
p_rig_o	python two.py p_rig_o.json "soft=0 O1=1 O2=-1 g=.2 H=.5 steps=100 budget=1500" "soft=0 O1=1 O2=-1 g=.05 H=.5 steps=100 budget=1500"
p_mix_a	python two.py p_mix_a.json "soft=0 soft2=1 V=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 soft2=1 V=1 g=.05 H=.5 steps=100 budget=1500"
p_mix_s	python two.py p_mix_s.json "soft=0 soft2=1 W=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 soft2=1 W=1 g=.05 H=.5 steps=100 budget=1500"
p_mix_c	python two.py p_mix_c.json "soft=0 soft2=1 O1=1 O2=1 g=.2 H=.5 steps=100 budget=1500" "soft=0 soft2=1 O1=1 O2=1 g=.05 H=.5 steps=100 budget=1500"
p_mix_o	python two.py p_mix_o.json "soft=0 soft2=1 O1=1 O2=-1 g=.2 H=.5 steps=100 budget=1500" "soft=0 soft2=1 O1=1 O2=-1 g=.05 H=.5 steps=100 budget=1500"
q_rub_a	python two.py q_rub_a.json "soft=1 V=1 g=.2 H=.25 h=.5 steps=100 budget=1600" "soft=1 V=1 g=.05 H=.25 h=.5 steps=100 budget=1600"
q_rub_s	python two.py q_rub_s.json "soft=1 W=1 g=.2 H=.25 h=.5 steps=100 budget=1600" "soft=1 W=1 g=.05 H=.25 h=.5 steps=100 budget=1600"
u_rub	python two.py u_rub.json "soft=1 rho_s=10 V=1 g=.4 H=.5 dt=.01 steps=300 budget=1600" "soft=1 rho_s=10 V=1 g=.4 H=.5 dt=.04 steps=100 budget=1600"
v_rub	python two.py v_rub.json "soft=1 V=.3 W=.3 O1=.5 g=.1 H=.5 mu=.5 steps=300 budget=3000"
q_rig_a	python two.py q_rig_a.json "soft=0 V=1 g=.2 H=.25 h=.5 steps=100 budget=1600" "soft=0 V=1 g=.05 H=.25 h=.5 steps=100 budget=1600"
q_rig_s	python two.py q_rig_s.json "soft=0 W=1 g=.2 H=.25 h=.5 steps=100 budget=1600" "soft=0 W=1 g=.05 H=.25 h=.5 steps=100 budget=1600"
u_rig	python two.py u_rig.json "soft=0 rho_s=10 V=1 g=.4 H=.5 dt=.01 steps=300 budget=1600" "soft=0 rho_s=10 V=1 g=.4 H=.5 dt=.04 steps=100 budget=1600"
v_rig	python two.py v_rig.json "soft=0 V=.3 W=.3 O1=.5 g=.1 H=.5 mu=.5 steps=300 budget=3000"
