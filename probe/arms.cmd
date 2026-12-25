a_disc_50	python fcase.py a_disc_50 case=disc h=0.5 H=0.25 dt=0.04,case=disc h=0.5 H=0.25 dt=0.02,case=disc h=0.5 H=0.25 dt=0.01,case=disc h=1 H=0.5 dt=0.02
a_disc_502	python fcase.py a_disc_502 case=disc h=0.5 H=0.25 dt=0.04 file=cases2.json,case=disc h=0.5 H=0.25 dt=0.02 file=cases2.json,case=disc h=0.5 H=0.25 dt=0.01 file=cases2.json,case=disc h=1 H=0.5 dt=0.02 file=cases2.json
r_disc	python rcase.py r2_disc.json disc2 .15 .12 .02 && python rcase.py r3_disc.json disc2 .1 .06 .01
a_ell_50	python fcase.py a_ell_50 case=ell h=0.5 H=0.25 dt=0.04,case=ell h=0.5 H=0.25 dt=0.02,case=ell h=0.5 H=0.25 dt=0.01,case=ell h=1 H=0.5 dt=0.02
a_ell_502	python fcase.py a_ell_502 case=ell h=0.5 H=0.25 dt=0.04 file=cases2.json,case=ell h=0.5 H=0.25 dt=0.02 file=cases2.json,case=ell h=0.5 H=0.25 dt=0.01 file=cases2.json,case=ell h=1 H=0.5 dt=0.02 file=cases2.json
r_ell	python rcase.py r2_ell.json ell2 .15 .12 .02 && python rcase.py r3_ell.json ell2 .1 .06 .01
a_rod_50	python fcase.py a_rod_50 case=rod h=0.5 H=0.25 dt=0.04,case=rod h=0.5 H=0.25 dt=0.02,case=rod h=0.5 H=0.25 dt=0.01,case=rod h=1 H=0.5 dt=0.02
a_rod_502	python fcase.py a_rod_502 case=rod h=0.5 H=0.25 dt=0.04 file=cases2.json,case=rod h=0.5 H=0.25 dt=0.02 file=cases2.json,case=rod h=0.5 H=0.25 dt=0.01 file=cases2.json,case=rod h=1 H=0.5 dt=0.02 file=cases2.json
r_rod	python rcase.py r2_rod.json rod2 .15 .12 .02 && python rcase.py r3_rod.json rod2 .1 .06 .01
a_L_50	python fcase.py a_L_50 case=L h=0.5 H=0.25 dt=0.04,case=L h=0.5 H=0.25 dt=0.02,case=L h=0.5 H=0.25 dt=0.01,case=L h=1 H=0.5 dt=0.02
a_L_502	python fcase.py a_L_502 case=L h=0.5 H=0.25 dt=0.04 file=cases2.json,case=L h=0.5 H=0.25 dt=0.02 file=cases2.json,case=L h=0.5 H=0.25 dt=0.01 file=cases2.json,case=L h=1 H=0.5 dt=0.02 file=cases2.json
r_L	python rcase.py r2_L.json L2 .15 .12 .02 && python rcase.py r3_L.json L2 .1 .06 .01
a_softdisc_50	python fcase.py a_softdisc_50 case=softdisc h=0.5 H=0.25 dt=0.04,case=softdisc h=0.5 H=0.25 dt=0.02,case=softdisc h=0.5 H=0.25 dt=0.01,case=softdisc h=1 H=0.5 dt=0.02
a_softdisc_502	python fcase.py a_softdisc_502 case=softdisc h=0.5 H=0.25 dt=0.04 file=cases2.json,case=softdisc h=0.5 H=0.25 dt=0.02 file=cases2.json,case=softdisc h=0.5 H=0.25 dt=0.01 file=cases2.json,case=softdisc h=1 H=0.5 dt=0.02 file=cases2.json
r_softdisc	python rcase.py r2_softdisc.json softdisc2 .15 .12 .02 && python rcase.py r3_softdisc.json softdisc2 .1 .06 .01
a_softell_50	python fcase.py a_softell_50 case=softell h=0.5 H=0.25 dt=0.04,case=softell h=0.5 H=0.25 dt=0.02,case=softell h=0.5 H=0.25 dt=0.01,case=softell h=1 H=0.5 dt=0.02
a_softell_502	python fcase.py a_softell_502 case=softell h=0.5 H=0.25 dt=0.04 file=cases2.json,case=softell h=0.5 H=0.25 dt=0.02 file=cases2.json,case=softell h=0.5 H=0.25 dt=0.01 file=cases2.json,case=softell h=1 H=0.5 dt=0.02 file=cases2.json
r_softell	python rcase.py r2_softell.json softell2 .15 .12 .02 && python rcase.py r3_softell.json softell2 .1 .06 .01
a_softrod_50	python fcase.py a_softrod_50 case=softrod h=0.5 H=0.25 dt=0.04,case=softrod h=0.5 H=0.25 dt=0.02,case=softrod h=0.5 H=0.25 dt=0.01,case=softrod h=1 H=0.5 dt=0.02
a_softrod_502	python fcase.py a_softrod_502 case=softrod h=0.5 H=0.25 dt=0.04 file=cases2.json,case=softrod h=0.5 H=0.25 dt=0.02 file=cases2.json,case=softrod h=0.5 H=0.25 dt=0.01 file=cases2.json,case=softrod h=1 H=0.5 dt=0.02 file=cases2.json
r_softrod	python rcase.py r2_softrod.json softrod2 .15 .12 .02 && python rcase.py r3_softrod.json softrod2 .1 .06 .01
a_core_50	python fcase.py a_core_50 case=core h=0.5 H=0.25 dt=0.04 ex=1,case=core h=0.5 H=0.25 dt=0.02 ex=1,case=core h=0.5 H=0.25 dt=0.01 ex=1,case=core h=1 H=0.5 dt=0.02 ex=1
a_core_502	python fcase.py a_core_502 case=core h=0.5 H=0.25 dt=0.04 ex=1 file=cases2.json,case=core h=0.5 H=0.25 dt=0.02 ex=1 file=cases2.json,case=core h=0.5 H=0.25 dt=0.01 ex=1 file=cases2.json,case=core h=1 H=0.5 dt=0.02 ex=1 file=cases2.json
r_core	python rcase.py r2_core.json core2 .15 .12 .02 && python rcase.py r3_core.json core2 .1 .06 .01
a_two_50	python fcase.py a_two_50 case=two h=0.5 H=0.25 dt=0.04,case=two h=0.5 H=0.25 dt=0.02,case=two h=0.5 H=0.25 dt=0.01,case=two h=1 H=0.5 dt=0.02
a_two_502	python fcase.py a_two_502 case=two h=0.5 H=0.25 dt=0.04 file=cases2.json,case=two h=0.5 H=0.25 dt=0.02 file=cases2.json,case=two h=0.5 H=0.25 dt=0.01 file=cases2.json,case=two h=1 H=0.5 dt=0.02 file=cases2.json
r_two	python rcase.py r2_two.json two2 .15 .12 .02 && python rcase.py r3_two.json two2 .1 .06 .01
a_twosoft_50	python fcase.py a_twosoft_50 case=twosoft h=0.5 H=0.25 dt=0.04,case=twosoft h=0.5 H=0.25 dt=0.02,case=twosoft h=0.5 H=0.25 dt=0.01,case=twosoft h=1 H=0.5 dt=0.02
a_twosoft_502	python fcase.py a_twosoft_502 case=twosoft h=0.5 H=0.25 dt=0.04 file=cases2.json,case=twosoft h=0.5 H=0.25 dt=0.02 file=cases2.json,case=twosoft h=0.5 H=0.25 dt=0.01 file=cases2.json,case=twosoft h=1 H=0.5 dt=0.02 file=cases2.json
r_twosoft	python rcase.py r2_twosoft.json twosoft2 .15 .12 .02 && python rcase.py r3_twosoft.json twosoft2 .1 .06 .01
a_rod_252	python fcase.py a_rod_252 case=rod h=.25 H=.125 dt=.02 file=cases2.json
a_two_252	python fcase.py a_two_252 case=two h=.25 H=.125 dt=.02 file=cases2.json
a_twosoft_252	python fcase.py a_twosoft_252 case=twosoft h=.25 H=.125 dt=.02 file=cases2.json
a_softrod_252	python fcase.py a_softrod_252 case=softrod h=.25 H=.125 dt=.02 file=cases2.json
a_L_252	python fcase.py a_L_252 case=L h=.25 H=.125 dt=.02 file=cases2.json
a_core_252	python fcase.py a_core_252 case=core h=.25 H=.125 dt=.02 file=cases2.json ex=1
