w0	DEEP=1 FDEEP=2 python -W ignore wall.py out solve,T1,0 solve,T1,1
w1	DEEP=3 FDEEP=4 python -W ignore wall.py out solve,T1,1
w2	DEEP=2 FDEEP=3 python -W ignore wall.py out net,T1 solve,T2,1
w3	DEEP=4 FDEEP=5 python -W ignore wall.py out net,T1
w4	DEEP=2 FDEEP=3 python -W ignore wall.py out net,shaft4 net,shaft9 net,shaft14
w5	DEEP=2 FDEEP=3 python -W ignore wall.py out plant,T1
w6	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft9,0 solve,shaft9,1
w7	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft4,0 solve,shaft4,1
