old	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 x=3.88651 tilt=.34875 "z=np.arange(1.2300,1.2400,.00025)" tag=z_old
gpt	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 x=3.88651 tilt=.34875 "z=np.arange(1.2300,1.2400,.00025)" gpt=1 tag=z_gpt
cut	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 x=3.88651 tilt=.34875 "z=np.arange(1.2300,1.2400,.00025)" deep=5 tag=z_cut
c2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 x=3.88651 tilt=.34875 "z=np.arange(1.2300,1.2400,.00025)" deep=2 tag=z_cut2
