K7	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 K=.7 T=1.5 "near=(.15,)" n=4 nr=4 tag=K7
K9	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 K=.9 T=1.5 "near=(.15,)" n=4 nr=4 tag=K9
q10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=6 nr=6 tag=q10
