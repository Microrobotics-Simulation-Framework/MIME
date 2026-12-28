path0	python run.py path 1.6 .8 0 one,shl .8
m_b_100	python run.py march 1.6 .8 .3 100 lay4,shl4 1.5 12
m_p_100	python run.py march 1.8 .05 .1 100 lay4,shl4 1.5 12
m_b_1000	python run.py march 1.6 .8 .3 1000 lay4,shl4 1.5 12
m_p_1000	python run.py march 1.8 .05 .1 1000 lay4,shl4 1.5 12
r_p05_al	python run.py rest 1.8 .05 none 0 0 sh2,shl,shl3,shl_h2,lean .5
r_p05_p1	python run.py rest 1.8 .05 .1 0 0 sh2,shl,shl3,shl_h2,lean .5
r_p05_p03	python run.py rest 1.8 .05 .03 0 0 sh2,shl,shl3,shl_h2,lean .5
r_p01_al	python run.py rest 1.8 .01 none 0 0 sh2,shl,shl3,shl_h2,lean .5
r_p01_p03	python run.py rest 1.8 .01 .03 0 0 sh2,shl,shl3,shl_h2,lean .5
r_b_p02	python run.py rest 1.6 .8 .02 0 0 sh2,shl,shl3,shl_h2,lean .5
r_L	python run.py rest 1.4 -.4 .1 .4 0 sh2,shl,shl3,shl_h2,lean .5
