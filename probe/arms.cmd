r11jb-fnb-fx1-f-r3	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python ref.py fX1 FLAGSHIP dt=.00625 out=R_fX1_FLAGSHIP_b ) & wait
