h1	python -W ignore sps.py hard har_c_05.json say=0  ; python -W ignore sps.py hard har_c_025.json say=0 dt=.025  ; python -W ignore sps.py hard har_c_h0075_05.json say=0 h0=.0075
h2	python -W ignore sps.py hard har_c_h015_05.json say=0 h0=.015  ; python -W ignore sps.py hard har_c_h015_025.json say=0 h0=.015 dt=.025
s1	python -W ignore sps.py softer sof_c_05.json say=0 cell=.3333333333  ; python -W ignore sps.py softer sof_c_025.json say=0 cell=.3333333333 dt=.025  ; python -W ignore sps.py softer sof_c_h08_05.json say=0 cell=.3333333333 h0=.08
s2	python -W ignore sps.py softer sof_c_h015_05.json say=0 cell=.3333333333 h0=.015 T=2 ; python -W ignore sps.py softer sof_c_h015_025.json say=0 cell=.3333333333 h0=.015 dt=.025
s3	python -W ignore sps.py softer sof_c_h0075_05.json say=0 cell=.3333333333 h0=.0075  ; python -W ignore sps.py softer sof_c_h0075_025.json say=0 cell=.3333333333 h0=.0075 dt=.025
r1	python -W ignore sps.py release rel_c_05.json say=0  ; python -W ignore sps.py release rel_c_025.json say=0 dt=.025
r2	python -W ignore sps.py release rel_c_h015_05.json say=0 h0=.015  ; python -W ignore sps.py release rel_c_h015_025.json say=0 h0=.015 dt=.025
r3	python -W ignore sps.py release rel_c_0125.json say=0 dt=.0125
d1	python -W ignore sps.py dense den_c_05.json say=0  ; python -W ignore sps.py dense den_c_025.json say=0 dt=.025  ; python -W ignore sps.py stiff sti_c_05.json say=0  ; python -W ignore sps.py stiff sti_c_025.json say=0 dt=.025
d2	python -W ignore sps.py dense den_c_fine_0125.json say=0 h0=.015 g=.3 cell=.25 dt=.0125
v1	python -W ignore sps.py release rel_c_a0_05.json say=0 aug=0 ; python -W ignore sps.py release rel_c_a0_025.json say=0 aug=0 dt=.025  ; python -W ignore sps.py hard har_c_a0_h015_05.json say=0 aug=0 h0=.015  ; python -W ignore sps.py softer sof_c_a0_05.json say=0 cell=.3333333333 aug=0 ; python -W ignore sps.py softer sof_c_a0_h015_05.json say=0 cell=.3333333333 aug=0 h0=.015
p1	python -W ignore sps.py release rel_c_pts_h015_05.json say=0 h0=.015 nq=5 gp=7 ; python -W ignore sps.py softer sof_c_pts_h015_05.json say=0 cell=.3333333333 h0=.015 nq=5 gp=7
w1	python -W ignore sps.py hard har_c_g8_05.json say=0 g=.8 ; python -W ignore sps.py release rel_c_g8_05.json say=0 g=.8 ; python -W ignore sps.py softer sof_c_g8_05.json say=0 cell=.3333333333 g=.8 ; python -W ignore sps.py softer sof_c_g8_h015_05.json say=0 cell=.3333333333 g=.8 h0=.015
