x01g	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 tag=x01g
x01q	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 "near=(.15,)" n=6 nr=6 tag=x01q
x01m	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 "near=(.15,.3,.7)" n=4 nr=4 tag=x01m
x01n	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 h=.5 "near=(.075,)" n=4 nr=4 min=170 tag=x01n
