r60	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 wit=0 P=60 T=1.5 n=6 nr=6 tag=close_60
r90	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 wit=0 P=90 T=1.3 n=6 nr=6 tag=close_90
r90c	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 wit=0 P=90 T=1.3 n=5 nr=5 tag=close_90_n5
