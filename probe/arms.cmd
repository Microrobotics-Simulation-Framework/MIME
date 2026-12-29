f	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 T=.5 tag=a_f
c	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 T=.5 "near=(.15,)" n=4 nr=4 tag=a_c
d	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 T=.5 per=48 tag=a_d
e	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 T=.5 "near=(.15,)" n=4 nr=4 tag=a_e
