h1	python -W ignore sps.py hard har_025.json say=0 dt=.025 ; python -W ignore sps.py hard har_h015_05.json say=0 h0=.015
h2	python -W ignore sps.py hard har_h015_025.json say=0 h0=.015 dt=.025 ; python -W ignore sps.py hard har_h0075_05.json say=0 h0=.0075
s1	python -W ignore sps.py softer sof_05.json say=0 cell=.3333333333  ; python -W ignore sps.py softer sof_025.json say=0 cell=.3333333333 dt=.025
s2	python -W ignore sps.py softer sof_h015_05.json say=0 cell=.3333333333 h0=.015 ; python -W ignore sps.py softer sof_h015_025.json say=0 cell=.3333333333 h0=.015 dt=.025
s3	python -W ignore sps.py softer sof_h0075_05.json say=0 cell=.3333333333 h0=.0075 ; python -W ignore sps.py softer sof_h08_05.json say=0 cell=.3333333333 h0=.08
r1	python -W ignore sps.py release rel_05.json say=0  ; python -W ignore sps.py release rel_025.json say=0 dt=.025
r2	python -W ignore sps.py release rel_h015_05.json say=0 h0=.015 ; python -W ignore sps.py release rel_h015_025.json say=0 h0=.015 dt=.025
r3	python -W ignore sps.py release rel_0125.json say=0 dt=.0125
d1	python -W ignore sps.py dense den_05.json say=0  ; python -W ignore sps.py dense den_025.json say=0 dt=.025 ; python -W ignore sps.py stiff sti_05.json say=0  ; python -W ignore sps.py stiff sti_025.json say=0 dt=.025
v1	python -W ignore sps.py release rel_a0_05.json say=0 aug=0 ; python -W ignore sps.py release rel_a0_025.json say=0 aug=0 dt=.025 ; python -W ignore sps.py hard har_a0_h015_05.json say=0 aug=0 h0=.015 ; python -W ignore sps.py softer sof_a0_05.json say=0 cell=.3333333333 aug=0 ; python -W ignore sps.py softer sof_a0_h015_05.json say=0 cell=.3333333333 aug=0 h0=.015
p1	python -W ignore sps.py release rel_pts_05.json say=0 nq=5 gp=7 ; python -W ignore sps.py hard har_pts_h015_05.json say=0 h0=.015 nq=5 gp=7 ; python -W ignore sps.py softer sof_pts_05.json say=0 cell=.3333333333 nq=5 gp=7
c1	python -W ignore sps.py release rel_G_05.json say=0 Gx=1.1 ; python -W ignore sps.py hard har_G_05.json say=0 Gx=1.1 ; python -W ignore sps.py hard har_plain_05.json say=0 elem=0 ; python -W ignore sps.py release rel_plain_05.json say=0 elem=0
w1	python -W ignore sps.py hard har_g8_05.json say=0 g=.8 ; python -W ignore sps.py release rel_g8_05.json say=0 g=.8 ; python -W ignore sps.py softer sof_g8_05.json say=0 cell=.3333333333 g=.8 ; python -W ignore sps.py dense den_c25_025.json say=0 cell=.25 dt=.025
