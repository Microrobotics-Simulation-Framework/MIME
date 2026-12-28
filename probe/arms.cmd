fd10	python fast.py out/ld_10_h1_d125.json scene=ld rho=10 h=1 dt=.125 ; python fast.py out/ld_10_h1_d25.json scene=ld rho=10 h=1 dt=.25
fd20	python fast.py out/ld_20_h1_d125.json scene=ld rho=20 h=1 dt=.125 ; python fast.py out/ld_20_h1_d25.json scene=ld rho=20 h=1 dt=.25
fs10	python fast.py out/ls_10_h1_d125.json scene=ls rho=10 h=1 dt=.125 ; python fast.py out/ls_10_h1_d25.json scene=ls rho=10 h=1 dt=.25
fs20	python fast.py out/ls_20_h1_d125.json scene=ls rho=20 h=1 dt=.125 ; python fast.py out/ls_20_h1_d25.json scene=ls rho=20 h=1 dt=.25
fs20h	python fast.py out/ls_20_h.5_d25.json scene=ls rho=20 h=.5 dt=.25
