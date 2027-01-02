r11jb-faa-fa1-f-n0	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python run.py scenes.json fA1 FLAGSHIP .025 out/N_fA1_FLAGSHIP_.025.json grid=.025 ) & wait
r11jb-faa-fa1-f-n1	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python run.py scenes.json fA1 FLAGSHIP .05 out/N_fA1_FLAGSHIP_.05.json grid=.025 ) & wait
r11jb-faa-fx1-f-n0	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python run.py scenes.json fX1 FLAGSHIP .025 out/N_fX1_FLAGSHIP_.025.json grid=.025 ) & wait
r11jb-faa-fx1-f-n1	mkdir -p out ; ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 timeout 3250 python run.py scenes.json fX1 FLAGSHIP .05 out/N_fX1_FLAGSHIP_.05.json grid=.025 ) & wait
