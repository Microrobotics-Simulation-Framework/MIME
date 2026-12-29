b12	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 per=12 tag=b12
m25	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 mh=.25 min=100 tag=m25
nh	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 h=.5 "near=(.075,)" n=4 nr=4 per=12 min=100 tag=nh
x5	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 ct=1e-4 "near=(.15,)" n=4 nr=4 tag=x5
