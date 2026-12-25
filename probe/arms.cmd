q5	mkdir -p out && python upx.py out l06 b=12,12,20 mc=300000 tag=_q2
q6	mkdir -p out && python upx.py out l06 a=8,8,12 b=12,12,20 tag=_q4
q7	mkdir -p out && python upx.py out l04 b=10,10,16 mc=300000 tag=_q1
r0	mkdir -p out && TAG=3 python runbx.py s02 8:1:6 9:1:6 10:1:5
r1	mkdir -p out && TAG=3 python runbx.py l03 8:1:6 9:1:6 10:1:5
