fc	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free every=4 G=1e6 "near=(.15,)" n=4 T=.8 tag=free_1e6_coarse
fd	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free every=4 G=1e6 "near=(.15,)" n=4 dt=.025 T=.6 tag=free_1e6_coarse_half
f6	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free every=4 G=1e6 T=.8 tag=free_1e6
f4	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free every=4 G=1e4 T=.8 "near=(.15,)" n=4 tag=free_1e4_coarse
