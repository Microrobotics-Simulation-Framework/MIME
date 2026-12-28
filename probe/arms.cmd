a	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 bash -c 'for f in 15 30 60; do python -W ignore run3.py block "near=(.15,)" n=4 f0=$f tag=find_$f every=5; done'
b	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e6 tag=free_1e6 every=5
c	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e4 tag=free_1e4 every=5
