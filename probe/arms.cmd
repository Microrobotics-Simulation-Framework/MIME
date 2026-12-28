s1	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.3 wit=0 "room=(12,10,10)" tag=blockb
