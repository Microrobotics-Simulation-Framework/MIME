r11jb-fpb-fa1-f-c0	mkdir -p out ; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3400 python run.py scenes.json fA1 FLAGSHIP .05 out/C_fA1_FLAGSHIP_.05.json grid=.025
