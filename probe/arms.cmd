A	python run.py t8U tip 8 0.3 U 60 401
B	python run.py t8U3 tip 8 1e-3 U 40 403 && python run.py t8Xf tip 8 0.3 Xf 60 401
C	python run.py t16U tip 16 0.3 U 24 411
D	python run.py t16Xf tip 16 0.3 Xf 24 411
E	python run.py l8U lat 8 0.3 U 12 45 && python run.py l8Xf lat 8 0.3 Xf 12 45 && python run.py l8U2 lat 8 1e-2 U 8 46 && python run.py l8W lat 8 0.3 W 12 45
F	python run.py l16U lat 16 0.3 U 6 46 && python run.py l16Xf lat 16 0.3 Xf 6 46
G	python run.py k8U kick 8 0.3 U 501 && python run.py k8Xf kick 8 0.3 Xf 501
H	python run.py k16U kick 16 0.3 U 501
I	python run.py s8 sealed 8 0.3,1e-2,1e-6 0.37,0.81,0.05 H,HC,U,UC && python run.py s16 sealed 16 0.3,1e-2,1e-6 0.37,0.81 H,HC,U,UC
J	python run.py c8 conv 8 U,H && python run.py c16 conv 16 U,H
K	NQ=7 python run.py c32 conv 32 U,H
L	python run.py q8U path 8 0.3 U 0.37 && python run.py q8Ua path 8 0.3 Ua 0.37 && python run.py q8Ub path 8 0.3 Ub 0.37 && python run.py q8Xf path 8 0.3 Xf 0.37 && python run.py z8 seal 8 0.3 U,Xf
M	python run.py q16U path 16 0.3 U 0.37 && python run.py q16H path 16 0.3 H 0.37
N	python run.py t8Ua tip 8 0.3 Ua 30 401 && python run.py t8Ub tip 8 0.3 Ub 30 401 && python run.py t8Uh tip 8 0.3 Uh 30 401
