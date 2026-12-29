y01	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 T=1 "near=(.15,)" n=4 nr=4 ct=1e-4 tag=y01
x01	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 "near=(.15,)" n=4 nr=4 tag=x01
x01h	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 per=48 "near=(.15,)" n=4 nr=4 tag=x01h
x01f	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 tag=x01f
