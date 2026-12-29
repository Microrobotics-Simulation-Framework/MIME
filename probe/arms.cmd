f10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 tag=f10
c10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 tag=c10
c10h	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 per=48 "near=(.15,)" n=4 nr=4 tag=c10h
h10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 tag=h10
o10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py off10 "near=(.15,)" n=4 nr=4 tag=o10
w10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py stand10 "near=(.15,)" n=4 nr=4 tag=w10
k10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py half10 "near=(.15,)" n=4 nr=4 tag=k10
c01	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 "near=(.15,)" n=4 nr=4 tag=c01
f01	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 tag=f01
c01h	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 per=48 "near=(.15,)" n=4 nr=4 tag=c01h
t10	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py thin10 n=4 nr=4 tag=t10
t01	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py thin01 n=4 nr=4 tag=t01
