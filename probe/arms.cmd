y1	python -W ignore sps.py dense g10_h03_05.json say=0 G=10 cell=.3333333333 ; python -W ignore sps.py dense g10_h015_025.json say=0 G=10 cell=.3333333333 h0=.015 dt=.025
y2	python -W ignore sps.py hard hg1000_h03_05.json say=0 G=1000 cell=.3333333333 ; python -W ignore sps.py hard hg1000_h015_025.json say=0 G=1000 cell=.3333333333 h0=.015 dt=.025
y3	python -W ignore sps.py softer sof_c_a64_h0075_05.json say=0 aug=64 cell=.3333333333 h0=.0075 ; python -W ignore sps.py softer sof_c_a4_h0075_05.json say=0 aug=4 cell=.3333333333 h0=.0075
