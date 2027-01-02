r11jb-foa-fa1-f-c1	mkdir -p out ; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3400 python run.py scenes.json fA1 FLAGSHIP .025 out/C_fA1_FLAGSHIP_.025.json grid=.025
