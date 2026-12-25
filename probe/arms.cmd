q_rod_25	python acase.py q_rod_25 case=rod h=.25 H=.125 dt=.02 part=.15
q_L_25	python acase.py q_L_25 case=L h=.25 H=.125 dt=.02 part=.15
q_two_25	python acase.py q_two_25 case=two h=.25 H=.125 dt=.02 part=.15
q_ell_25	python acase.py q_ell_25 case=ell h=.25 H=.125 dt=.02 part=.15
q_twosoft	python acase.py q_twosoft case=twosoft h=1 H=0.5 dt=0.04 part=.15,case=twosoft h=1 H=0.5 dt=0.02 part=.15,case=twosoft h=1 H=0.5 dt=0.01 part=.15,case=twosoft h=0.5 H=0.25 dt=0.04 part=.15,case=twosoft h=0.5 H=0.25 dt=0.02 part=.15,case=twosoft h=0.5 H=0.25 dt=0.01 part=.15
q_twosoft_25	python acase.py q_twosoft_25 case=twosoft h=.25 H=.125 dt=.02 part=.15
q_softell	python acase.py q_softell case=softell h=1 H=0.5 dt=0.04 part=.15,case=softell h=1 H=0.5 dt=0.02 part=.15,case=softell h=1 H=0.5 dt=0.01 part=.15,case=softell h=0.5 H=0.25 dt=0.04 part=.15,case=softell h=0.5 H=0.25 dt=0.02 part=.15,case=softell h=0.5 H=0.25 dt=0.01 part=.15
q_softell_25	python acase.py q_softell_25 case=softell h=.25 H=.125 dt=.02 part=.15
q_disc	python acase.py q_disc case=disc h=1 H=0.5 dt=0.04 part=.15,case=disc h=1 H=0.5 dt=0.02 part=.15,case=disc h=1 H=0.5 dt=0.01 part=.15,case=disc h=0.5 H=0.25 dt=0.04 part=.15,case=disc h=0.5 H=0.25 dt=0.02 part=.15,case=disc h=0.5 H=0.25 dt=0.01 part=.15
q_disc_25	python acase.py q_disc_25 case=disc h=.25 H=.125 dt=.02 part=.15
q_softdisc	python acase.py q_softdisc case=softdisc h=1 H=0.5 dt=0.04 part=.15,case=softdisc h=1 H=0.5 dt=0.02 part=.15,case=softdisc h=1 H=0.5 dt=0.01 part=.15,case=softdisc h=0.5 H=0.25 dt=0.04 part=.15,case=softdisc h=0.5 H=0.25 dt=0.02 part=.15,case=softdisc h=0.5 H=0.25 dt=0.01 part=.15
q_softdisc_25	python acase.py q_softdisc_25 case=softdisc h=.25 H=.125 dt=.02 part=.15
q_thin	python acase.py q_thin case=rod h=.5 H=.25 dt=.02 part=0.08,case=rod h=.5 H=.25 dt=.02 part=0.04,case=L h=.5 H=.25 dt=.02 part=0.08,case=L h=.5 H=.25 dt=.02 part=0.04,case=two h=.5 H=.25 dt=.02 part=0.08,case=two h=.5 H=.25 dt=.02 part=0.04
q_soft	python acase.py q_soft case=softrod dt=.02 part=0.04,case=softrod dt=.02 part=0.15,case=softrod dt=.02 part=0.75
q_big	python acase.py q_big case=ell dt=.16 T=4.8 part=.15 rho=3 mu=0.0005,case=ell dt=.16 T=4.8 part=.15 rho=3 mu=0.05,case=L dt=.16 T=4.8 part=.15 rho=3 mu=0.0005,case=L dt=.16 T=4.8 part=.15 rho=3 mu=0.05,case=rod dt=.16 T=4.8 part=.15 rho=3 mu=0.0005,case=rod dt=.16 T=4.8 part=.15 rho=3 mu=0.05,case=softell dt=.16 T=4.8 part=.15 rho=3 mu=0.0005,case=softell dt=.16 T=4.8 part=.15 rho=3 mu=0.05,case=twosoft dt=.16 T=4.8 part=.15 rho=3 mu=0.0005,case=twosoft dt=.16 T=4.8 part=.15 rho=3 mu=0.05
q_rspd0	python rcase.py q_rspd0_1.json spd0 .012 .001 .05 && python rcase.py q_rspd0_2.json spd0 .008 .0006 .025
q_rspd3	python rcase.py q_rspd3_1.json spd3 .012 .001 .05 && python rcase.py q_rspd3_2.json spd3 .008 .0006 .025
