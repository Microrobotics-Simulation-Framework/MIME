c10r	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 mh=.33 tag=c10r
x01r	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 "near=(.15,)" n=4 nr=4 mh=.33 tag=x01r
