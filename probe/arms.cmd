v0	DEEP=1 FDEEP=2 python -W ignore wall.py out solve,T1,1 solve,T2,1
v1	DEEP=3 FDEEP=4 python -W ignore wall.py out solve,T1,1
v2	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft9,1 solve,shaft4,1 solve,shaft14,1
v3	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft9,0 solve,shaft14,0
v4	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft9,1,1 solve,shaft4,1,1
v5	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,shaft9,1,2
v6	DEEP=2 FDEEP=3 python -W ignore wall.py out solve,T1,1,1
