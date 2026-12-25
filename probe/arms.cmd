s1	DEEP=1 FDEEP=2 python -W ignore codes3.py out solve,T1~1.0~0
s2	DEEP=1 FDEEP=2 python -W ignore codes3.py out solve,T1~0.7~0
s3	DEEP=1 FDEEP=2 python -W ignore codes3.py out solve,T2~1.0~0
s4	DEEP=1 FDEEP=2 python -W ignore codes3.py out solve,S0~1.0~0
a0	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:0 accept,leaky:0
a1	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:1 accept,leaky:1
a2	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:2 accept,leaky:2
a3	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:3 accept,leaky:3
a4	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:4 accept,leaky:4
a5	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:5 accept,valid:0
a6	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:6 accept,valid:1
a7	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:7 accept,valid:2
a8	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:8 accept,valid:3
a9	DEEP=1 FDEEP=2 python -W ignore codes3.py out accept,sealed:9 accept,valid:4
