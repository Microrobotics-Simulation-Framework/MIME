t0	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.3 wit=0 tag=blocka
t2	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.3 wit=0 "room=(16,14,14)" tag=blockc
t3	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.3 wit=0 "room=(22,20,20)" tag=blockd
t4	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 T=.3 wit=0 "room=(12,10,10)" tag=blockb_fine
t5	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.3 tag=sheeta
t6	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.3 "room=(12,10,10)" tag=sheetb
t7	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.3 "half=(4,1.5,.05)" "room=(12,10,10)" tag=sheetb_long
t8	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.3 "room=(16,14,14)" tag=sheetc
t9	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.2 wit=0 "room=(32,30,30)" tag=blocke
u1	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block f0=25 "near=(.15,)" n=4 T=.2 wit=0 "at=(0,.1,0)" "room=(12,10,10)" tag=blockb_nomirror
u2	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py sheet G=1e5 wit=0 f0=60 T=.2 "at=(0,.1,0)" "room=(12,10,10)" tag=sheetb_nomirror
