E	python run.py t32H1 tip 32 0.3 H 10 101 && python run.py t32Xf1 tip 32 0.3 Xf 6 101
F	python run.py t16H3 tip 16 1e-3 H 24 103 && python run.py t16H0 tip 16 1 H 24 100 && python run.py t8H0 tip 8 1 H 40 100 && python run.py t8H2 tip 8 1e-2 H 40 102 && python run.py q16H path 16 0.3 H 0.37
G	NQ=16 python run.py t16Xc1n16 tip 16 0.3 Xc 12 101 && NQ=16 python run.py t8Xc1n16 tip 8 0.3 Xc 20 101 && python run.py q16Xc path 16 0.3 Xc 0.37
H	python run.py t8Xv1 tip 8 0.3 Xv 40 101 && python run.py t16Xv1 tip 16 0.3 Xv 12 101 && python run.py k8Xv1 kick 8 0.3 Xv 301 && python run.py q8Xv path 8 0.3 Xv 0.37 && python run.py q16Xv path 16 0.3 Xv 0.37
I	python run.py t16Xc3 tip 16 1e-3 Xc 24 103 && python run.py t16Xc0 tip 16 1 Xc 24 100 && python run.py k16Xf1 kick 16 0.3 Xf 301 && python run.py k8H3 kick 8 1e-3 H 303 && python run.py k8Xc3 kick 8 1e-3 Xc 303
