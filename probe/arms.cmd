l	mkdir -p ref; for f in sheet*.npz; do [ -f $f ] && mv $f ref/; done; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py lim 100 0 push_x,push_z,bend scene=sheet-100-0.1-0-None-0
a	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.9 tag=sheet60
b	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=150 T=.9 tag=sheet150
h	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.6 dt=.025 tag=sheet60_half
s	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.6 "at=(.5,0,.5)" tag=sheet60_shift
