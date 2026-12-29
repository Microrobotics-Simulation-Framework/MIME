v1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py thin10 n=4 nr=4 per=12 T=2 min=60 wit=0 ct=1e-4 tag=v1
v0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py thin10 n=4 nr=4 per=12 T=2 min=60 wit=0 ct=1e-4 six=0 tag=v0
h2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 per=12 min=80 ct=1e-4 wit=0 tag=h2
h3	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 per=12 min=80 ct=1e-4 wit=0 six=0 tag=h3
h4	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s10 h=.5 "near=(.075,)" n=4 nr=4 per=16 min=80 ct=1e-4 wit=0 tag=h4
