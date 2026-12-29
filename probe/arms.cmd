b1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 tag=b1
m1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 "near=(.15,)" n=4 nr=4 mh=.33 tag=m1
x1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1.5 ct=1e-4 "near=(.15,)" n=4 nr=4 mh=.33 tag=x1
t1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py thin10 n=4 nr=4 tag=t1
h1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 per=12 min=100 tag=h1
h0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 per=12 min=100 six=0 tag=h0
