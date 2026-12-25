r_disc	python rcase.py r1_disc.json disc .25 .3 .04 && python rcase.py r2_disc.json disc .15 .12 .02 && python rcase.py r3_disc.json disc .1 .06 .01
r_ell	python rcase.py r1_ell.json ell .25 .3 .04 && python rcase.py r2_ell.json ell .15 .12 .02 && python rcase.py r3_ell.json ell .1 .06 .01
r_rod	python rcase.py r1_rod.json rod .25 .3 .04 && python rcase.py r2_rod.json rod .15 .12 .02 && python rcase.py r3_rod.json rod .1 .06 .01
r_L	python rcase.py r1_L.json L .25 .3 .04 && python rcase.py r2_L.json L .15 .12 .02 && python rcase.py r3_L.json L .1 .06 .01
r_softdisc	python rcase.py r1_softdisc.json softdisc .25 .3 .04 && python rcase.py r2_softdisc.json softdisc .15 .12 .02 && python rcase.py r3_softdisc.json softdisc .1 .06 .01
r_softell	python rcase.py r1_softell.json softell .25 .3 .04 && python rcase.py r2_softell.json softell .15 .12 .02 && python rcase.py r3_softell.json softell .1 .06 .01
r_softrod	python rcase.py r1_softrod.json softrod .25 .3 .04 && python rcase.py r2_softrod.json softrod .15 .12 .02 && python rcase.py r3_softrod.json softrod .1 .06 .01
r_core	python rcase.py r1_core.json core .25 .3 .04 && python rcase.py r2_core.json core .15 .12 .02 && python rcase.py r3_core.json core .1 .06 .01
r_two	python rcase.py r1_two.json two .25 .3 .04 && python rcase.py r2_two.json two .15 .12 .02 && python rcase.py r3_two.json two .1 .06 .01
r_twosoft	python rcase.py r1_twosoft.json twosoft .25 .3 .04 && python rcase.py r2_twosoft.json twosoft .15 .12 .02 && python rcase.py r3_twosoft.json twosoft .1 .06 .01
a_disc_100	python acase.py a_disc_100 case=disc h=1 H=0.5 dt=0.04,case=disc h=1 H=0.5 dt=0.02,case=disc h=1 H=0.5 dt=0.01
a_disc_50	python acase.py a_disc_50 case=disc h=0.5 H=0.25 dt=0.04,case=disc h=0.5 H=0.25 dt=0.02,case=disc h=0.5 H=0.25 dt=0.01
a_disc_25	python acase.py a_disc_25 case=disc h=0.25 H=0.125 dt=0.04,case=disc h=0.25 H=0.125 dt=0.02,case=disc h=0.25 H=0.125 dt=0.01
a_ell_100	python acase.py a_ell_100 case=ell h=1 H=0.5 dt=0.04,case=ell h=1 H=0.5 dt=0.02,case=ell h=1 H=0.5 dt=0.01
a_ell_50	python acase.py a_ell_50 case=ell h=0.5 H=0.25 dt=0.04,case=ell h=0.5 H=0.25 dt=0.02,case=ell h=0.5 H=0.25 dt=0.01
a_ell_25	python acase.py a_ell_25 case=ell h=0.25 H=0.125 dt=0.04,case=ell h=0.25 H=0.125 dt=0.02,case=ell h=0.25 H=0.125 dt=0.01
a_rod_100	python acase.py a_rod_100 case=rod h=1 H=0.5 dt=0.04,case=rod h=1 H=0.5 dt=0.02,case=rod h=1 H=0.5 dt=0.01
a_rod_50	python acase.py a_rod_50 case=rod h=0.5 H=0.25 dt=0.04,case=rod h=0.5 H=0.25 dt=0.02,case=rod h=0.5 H=0.25 dt=0.01
a_rod_25	python acase.py a_rod_25 case=rod h=0.25 H=0.125 dt=0.04,case=rod h=0.25 H=0.125 dt=0.02,case=rod h=0.25 H=0.125 dt=0.01
a_L_100	python acase.py a_L_100 case=L h=1 H=0.5 dt=0.04,case=L h=1 H=0.5 dt=0.02,case=L h=1 H=0.5 dt=0.01
a_L_50	python acase.py a_L_50 case=L h=0.5 H=0.25 dt=0.04,case=L h=0.5 H=0.25 dt=0.02,case=L h=0.5 H=0.25 dt=0.01
a_L_25	python acase.py a_L_25 case=L h=0.25 H=0.125 dt=0.04,case=L h=0.25 H=0.125 dt=0.02,case=L h=0.25 H=0.125 dt=0.01
a_softdisc_100	python acase.py a_softdisc_100 case=softdisc h=1 H=0.5 dt=0.04,case=softdisc h=1 H=0.5 dt=0.02,case=softdisc h=1 H=0.5 dt=0.01
a_softdisc_50	python acase.py a_softdisc_50 case=softdisc h=0.5 H=0.25 dt=0.04,case=softdisc h=0.5 H=0.25 dt=0.02,case=softdisc h=0.5 H=0.25 dt=0.01
a_softdisc_25	python acase.py a_softdisc_25 case=softdisc h=0.25 H=0.125 dt=0.04,case=softdisc h=0.25 H=0.125 dt=0.02,case=softdisc h=0.25 H=0.125 dt=0.01
a_softell_100	python acase.py a_softell_100 case=softell h=1 H=0.5 dt=0.04,case=softell h=1 H=0.5 dt=0.02,case=softell h=1 H=0.5 dt=0.01
a_softell_50	python acase.py a_softell_50 case=softell h=0.5 H=0.25 dt=0.04,case=softell h=0.5 H=0.25 dt=0.02,case=softell h=0.5 H=0.25 dt=0.01
a_softell_25	python acase.py a_softell_25 case=softell h=0.25 H=0.125 dt=0.04,case=softell h=0.25 H=0.125 dt=0.02,case=softell h=0.25 H=0.125 dt=0.01
a_softrod_100	python acase.py a_softrod_100 case=softrod h=1 H=0.5 dt=0.04,case=softrod h=1 H=0.5 dt=0.02,case=softrod h=1 H=0.5 dt=0.01
a_softrod_50	python acase.py a_softrod_50 case=softrod h=0.5 H=0.25 dt=0.04,case=softrod h=0.5 H=0.25 dt=0.02,case=softrod h=0.5 H=0.25 dt=0.01
a_softrod_25	python acase.py a_softrod_25 case=softrod h=0.25 H=0.125 dt=0.04,case=softrod h=0.25 H=0.125 dt=0.02,case=softrod h=0.25 H=0.125 dt=0.01
a_two_100	python acase.py a_two_100 case=two h=1 H=0.5 dt=0.04,case=two h=1 H=0.5 dt=0.02,case=two h=1 H=0.5 dt=0.01
a_two_50	python acase.py a_two_50 case=two h=0.5 H=0.25 dt=0.04,case=two h=0.5 H=0.25 dt=0.02,case=two h=0.5 H=0.25 dt=0.01
a_two_25	python acase.py a_two_25 case=two h=0.25 H=0.125 dt=0.04,case=two h=0.25 H=0.125 dt=0.02,case=two h=0.25 H=0.125 dt=0.01
a_twosoft_100	python acase.py a_twosoft_100 case=twosoft h=1 H=0.5 dt=0.04,case=twosoft h=1 H=0.5 dt=0.02,case=twosoft h=1 H=0.5 dt=0.01
a_twosoft_50	python acase.py a_twosoft_50 case=twosoft h=0.5 H=0.25 dt=0.04,case=twosoft h=0.5 H=0.25 dt=0.02,case=twosoft h=0.5 H=0.25 dt=0.01
a_twosoft_25	python acase.py a_twosoft_25 case=twosoft h=0.25 H=0.125 dt=0.04,case=twosoft h=0.25 H=0.125 dt=0.02,case=twosoft h=0.25 H=0.125 dt=0.01
s_disc_1	python acase.py s_disc_1 case=disc rho=1 soft=1,case=disc rho=1 soft=0.1,case=disc rho=1 soft=0.01,case=disc rho=1 soft=0.001,case=disc rho=1 soft=0.0001,case=disc rho=1 soft=1e-05,case=disc rho=1 soft=1e-06,case=disc rho=1 soft=1e-08,case=disc rho=1 soft=1e-10,case=disc rho=1 soft=0
s_disc_10	python acase.py s_disc_10 case=disc rho=10 soft=1,case=disc rho=10 soft=0.1,case=disc rho=10 soft=0.01,case=disc rho=10 soft=0.001,case=disc rho=10 soft=0.0001,case=disc rho=10 soft=1e-05,case=disc rho=10 soft=1e-06,case=disc rho=10 soft=1e-08,case=disc rho=10 soft=1e-10,case=disc rho=10 soft=0
s_L_1	python acase.py s_L_1 case=L rho=1 soft=1,case=L rho=1 soft=0.1,case=L rho=1 soft=0.01,case=L rho=1 soft=0.001,case=L rho=1 soft=0.0001,case=L rho=1 soft=1e-05,case=L rho=1 soft=1e-06,case=L rho=1 soft=1e-08,case=L rho=1 soft=1e-10,case=L rho=1 soft=0
s_L_10	python acase.py s_L_10 case=L rho=10 soft=1,case=L rho=10 soft=0.1,case=L rho=10 soft=0.01,case=L rho=10 soft=0.001,case=L rho=10 soft=0.0001,case=L rho=10 soft=1e-05,case=L rho=10 soft=1e-06,case=L rho=10 soft=1e-08,case=L rho=10 soft=1e-10,case=L rho=10 soft=0
s_rod_1	python acase.py s_rod_1 case=rod rho=1 soft=1,case=rod rho=1 soft=0.1,case=rod rho=1 soft=0.01,case=rod rho=1 soft=0.001,case=rod rho=1 soft=0.0001,case=rod rho=1 soft=1e-05,case=rod rho=1 soft=1e-06,case=rod rho=1 soft=1e-08,case=rod rho=1 soft=1e-10,case=rod rho=1 soft=0
s_rod_10	python acase.py s_rod_10 case=rod rho=10 soft=1,case=rod rho=10 soft=0.1,case=rod rho=10 soft=0.01,case=rod rho=10 soft=0.001,case=rod rho=10 soft=0.0001,case=rod rho=10 soft=1e-05,case=rod rho=10 soft=1e-06,case=rod rho=10 soft=1e-08,case=rod rho=10 soft=1e-10,case=rod rho=10 soft=0
s_softell_1	python acase.py s_softell_1 case=softell rho=1 soft=1,case=softell rho=1 soft=0.1,case=softell rho=1 soft=0.01,case=softell rho=1 soft=0.001,case=softell rho=1 soft=0.0001,case=softell rho=1 soft=1e-05,case=softell rho=1 soft=1e-06,case=softell rho=1 soft=1e-08,case=softell rho=1 soft=1e-10,case=softell rho=1 soft=0
s_softell_10	python acase.py s_softell_10 case=softell rho=10 soft=1,case=softell rho=10 soft=0.1,case=softell rho=10 soft=0.01,case=softell rho=10 soft=0.001,case=softell rho=10 soft=0.0001,case=softell rho=10 soft=1e-05,case=softell rho=10 soft=1e-06,case=softell rho=10 soft=1e-08,case=softell rho=10 soft=1e-10,case=softell rho=10 soft=0
s_twosoft_1	python acase.py s_twosoft_1 case=twosoft rho=1 soft=1,case=twosoft rho=1 soft=0.1,case=twosoft rho=1 soft=0.01,case=twosoft rho=1 soft=0.001,case=twosoft rho=1 soft=0.0001,case=twosoft rho=1 soft=1e-05,case=twosoft rho=1 soft=1e-06,case=twosoft rho=1 soft=1e-08,case=twosoft rho=1 soft=1e-10,case=twosoft rho=1 soft=0
s_twosoft_10	python acase.py s_twosoft_10 case=twosoft rho=10 soft=1,case=twosoft rho=10 soft=0.1,case=twosoft rho=10 soft=0.01,case=twosoft rho=10 soft=0.001,case=twosoft rho=10 soft=0.0001,case=twosoft rho=10 soft=1e-05,case=twosoft rho=10 soft=1e-06,case=twosoft rho=10 soft=1e-08,case=twosoft rho=10 soft=1e-10,case=twosoft rho=10 soft=0
e_ell	python acase.py e_ell case=ell rho=0.1 mu=0.0005 dt=0.01 T=0.8,case=ell rho=0.1 mu=0.0005 dt=0.04 T=2.4,case=ell rho=0.1 mu=0.0005 dt=0.16 T=4.8,case=ell rho=0.1 mu=0.0 dt=0.04 T=1.6,case=ell rho=0.1 mu=0.05 dt=0.16 T=4.8,case=ell rho=3 mu=0.0005 dt=0.01 T=0.8,case=ell rho=3 mu=0.0005 dt=0.04 T=2.4,case=ell rho=3 mu=0.0005 dt=0.16 T=4.8,case=ell rho=3 mu=0.0 dt=0.04 T=1.6,case=ell rho=3 mu=0.05 dt=0.16 T=4.8
e_L	python acase.py e_L case=L rho=0.1 mu=0.0005 dt=0.01 T=0.8,case=L rho=0.1 mu=0.0005 dt=0.04 T=2.4,case=L rho=0.1 mu=0.0005 dt=0.16 T=4.8,case=L rho=0.1 mu=0.0 dt=0.04 T=1.6,case=L rho=0.1 mu=0.05 dt=0.16 T=4.8,case=L rho=3 mu=0.0005 dt=0.01 T=0.8,case=L rho=3 mu=0.0005 dt=0.04 T=2.4,case=L rho=3 mu=0.0005 dt=0.16 T=4.8,case=L rho=3 mu=0.0 dt=0.04 T=1.6,case=L rho=3 mu=0.05 dt=0.16 T=4.8
e_softell	python acase.py e_softell case=softell rho=0.1 mu=0.0005 dt=0.01 T=0.8,case=softell rho=0.1 mu=0.0005 dt=0.04 T=2.4,case=softell rho=0.1 mu=0.0005 dt=0.16 T=4.8,case=softell rho=0.1 mu=0.0 dt=0.04 T=1.6,case=softell rho=0.1 mu=0.05 dt=0.16 T=4.8,case=softell rho=3 mu=0.0005 dt=0.01 T=0.8,case=softell rho=3 mu=0.0005 dt=0.04 T=2.4,case=softell rho=3 mu=0.0005 dt=0.16 T=4.8,case=softell rho=3 mu=0.0 dt=0.04 T=1.6,case=softell rho=3 mu=0.05 dt=0.16 T=4.8
e_softdisc	python acase.py e_softdisc case=softdisc rho=0.1 mu=0.0005 dt=0.01 T=0.8,case=softdisc rho=0.1 mu=0.0005 dt=0.04 T=2.4,case=softdisc rho=0.1 mu=0.0005 dt=0.16 T=4.8,case=softdisc rho=0.1 mu=0.0 dt=0.04 T=1.6,case=softdisc rho=0.1 mu=0.05 dt=0.16 T=4.8,case=softdisc rho=3 mu=0.0005 dt=0.01 T=0.8,case=softdisc rho=3 mu=0.0005 dt=0.04 T=2.4,case=softdisc rho=3 mu=0.0005 dt=0.16 T=4.8,case=softdisc rho=3 mu=0.0 dt=0.04 T=1.6,case=softdisc rho=3 mu=0.05 dt=0.16 T=4.8
e_twosoft	python acase.py e_twosoft case=twosoft rho=0.1 mu=0.0005 dt=0.01 T=0.8,case=twosoft rho=0.1 mu=0.0005 dt=0.04 T=2.4,case=twosoft rho=0.1 mu=0.0005 dt=0.16 T=4.8,case=twosoft rho=0.1 mu=0.0 dt=0.04 T=1.6,case=twosoft rho=0.1 mu=0.05 dt=0.16 T=4.8,case=twosoft rho=3 mu=0.0005 dt=0.01 T=0.8,case=twosoft rho=3 mu=0.0005 dt=0.04 T=2.4,case=twosoft rho=3 mu=0.0005 dt=0.16 T=4.8,case=twosoft rho=3 mu=0.0 dt=0.04 T=1.6,case=twosoft rho=3 mu=0.05 dt=0.16 T=4.8
c_spin	python acase.py c_spin case=softdisc spin=1 dt=0.04,case=softdisc spin=1 dt=0.02,case=softdisc spin=0 dt=0.04,case=softdisc spin=0 dt=0.02
