g4	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e4 T=1 "near=(.15,)" n=4 nr=4 mh=.33 ct=1e-4 tag=g4
g3	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e3 T=1 "near=(.15,)" n=4 nr=4 mh=.33 ct=1e-4 tag=g3
g4p	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e4 T=1.5 "near=(.15,)" n=4 nr=4 ct=1e-4 tag=g4p
