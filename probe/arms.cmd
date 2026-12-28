h1	python fast.py out/td_25_h1_d5.json scene=td rho=25 h=1 dt=.5 ; python fast.py out/tb_25_h1_d5.json scene=tb rho=25 h=1 dt=.5 ; python fast.py out/td_100_h1_d5.json scene=td rho=100 h=1 dt=.5 ; python fast.py out/tb_100_h1_d5.json scene=tb rho=100 h=1 dt=.5
h2	python fast.py out/tb_37.5_h.5_d25.json scene=tb rho=37.5 h=.5 dt=.25 ; python fast.py out/e50_0_h.5_d25.json scene=e50 rho=0 h=.5 dt=.25
h3	python fast.py out/b17L_0_h.5_d25.json scene=b17L rho=0 h=.5 dt=.25
h4	python fast.py out/tb_25_h1_d25_nq16.json scene=tb rho=25 h=1 dt=.25 nq=16 ; python fast.py out/td_25_h1_d25_off.13,.44.json scene=td rho=25 h=1 dt=.25 off=.13,.44 ; python fast.py out/tb_100_h1_d125_T14.json scene=tb rho=100 h=1 dt=.125 T=14
