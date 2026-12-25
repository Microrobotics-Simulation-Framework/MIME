q0	mkdir -p out && python upx.py out e03 b=10,10,16 mc=200000 tag=_q1
q1	mkdir -p out && python upx.py out e03 b=12,12,20 tag=_q2
q2	mkdir -p out && python upx.py out e03 a=8,8,12 b=10,10,16 tag=_q3
q3	mkdir -p out && python upx.py out e03 a=8,8,12 b=12,12,20 tag=_q4
q4	mkdir -p out && python upx.py out e04 a=8,8,12 b=12,12,20 tag=_q4
