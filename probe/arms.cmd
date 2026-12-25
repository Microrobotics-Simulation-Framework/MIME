P	python run.py t8X11 tip 8 0.3 X1 40 101 && python run.py t8H11 tip 8 0.3 H1 40 101 && python run.py s8h sealed 8 0.7,0.3,1e-2,1e-4,1e-6 0.37,0.05,0.81 H1,H1C && python run.py k8X11 kick 8 0.3 X1 301 && python run.py k8H11 kick 8 0.3 H1 301
Q	python run.py t16X11 tip 16 0.3 X1 24 101 && python run.py s16h sealed 16 0.3,1e-2,1e-6 0.37,0.81 H1 && python run.py k16X11 kick 16 0.3 X1 301
R	python run.py t8X13 tip 8 1e-3 X1 40 103 && python run.py t8X10 tip 8 1 X1 40 100 && python run.py t8X12 tip 8 1e-2 X1 40 102 && python run.py k8X13 kick 8 1e-3 X1 303
S	python run.py q8X1 path 8 0.3 X1 0.37 && python run.py q16X1 path 16 0.3 X1 0.37 && python run.py e8X1 edge 8 0.3 X1 8 5 && python run.py e16X1 edge 16 0.3 X1 5 6 && python run.py q8H1 path 8 0.3 H1 0.37 && python run.py t16H11 tip 16 0.3 H1 12 101
T	NQ=7 python run.py t32X11 tip 32 0.3 X1 5 101 && NQ=7 python run.py s32h sealed 32 0.3 0.37 H,H1 && python run.py t16X13 tip 16 1e-3 X1 12 103
