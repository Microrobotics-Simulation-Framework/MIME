p60	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 T=.9 every=20 P=60 n=6 nr=6 tag=press_60
p90	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 T=.9 every=20 P=90 n=6 nr=6 tag=press_90
q60	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 T=.9 every=20 P=60 n=4 tag=press_60_n4
q60h	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" reach=2.2 gap=.4 T=.9 every=20 P=60 n=4 dt=.025 T=.6 tag=press_60_n4_half
