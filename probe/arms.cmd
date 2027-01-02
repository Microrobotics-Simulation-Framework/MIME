r11jb-gad-mu-f	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python run.py mu.json fZ1 FLAGSHIP .05 out/N_fZ1_FLAGSHIP_.05mu.json grid=.025 ) & wait
