A	python run.py t8W tip 8 0.3 W 60 201 && python run.py t8V tip 8 0.3 V 60 201
B	python run.py t8Xf tip 8 0.3 Xf 60 201 && python run.py t8H tip 8 0.3 H 60 201 && python run.py t8Wh tip 8 0.3 Wh 60 201
C	python run.py t8W3 tip 8 1e-3 W 40 203 && python run.py t8V3 tip 8 1e-3 V 40 203 && python run.py t8Xf3 tip 8 1e-3 Xf 40 203
C2	python run.py t8W1 tip 8 0.3 W1 40 201 && python run.py t8Wa tip 8 0.3 Wa 40 201 && python run.py t8Wb tip 8 0.3 Wb 40 201
D	python run.py t16W tip 16 0.3 W 24 211
E	python run.py t16V tip 16 0.3 V 24 211
F	python run.py t16Xf tip 16 0.3 Xf 24 211
G	python run.py k8W kick 8 0.3 W 301 && python run.py k8Xf kick 8 0.3 Xf 301 && python run.py k8V kick 8 0.3 V 301 && python run.py k8W1 kick 8 0.3 W1 301
H	python run.py k16W kick 16 0.3 W 301
H2	python run.py k16Xf kick 16 0.3 Xf 301
I	python run.py l8V lat 8 0.3 V 10 5 && python run.py l8W lat 8 0.3 W 10 5 && python run.py l8Xf lat 8 0.3 Xf 10 5 && python run.py l8H lat 8 0.3 H 10 5 && python run.py l8Vn lat 8 0.3 Vn 10 5
J	python run.py l16V lat 16 0.3 V 6 6 && python run.py l16Xf lat 16 0.3 Xf 6 6
K	python run.py s8 sealed 8 0.3,1e-2,1e-6 0.37,0.81,0.05 H,HC,W,WC,V,VC && python run.py s16 sealed 16 0.3,1e-2,1e-6 0.37,0.81 H,HC,W,WC,V,VC
L	python run.py c8 conv 8 H,Xf,W,V && python run.py c16 conv 16 H,Xf,W,V
M	NQ=7 python run.py c32 conv 32 H,Xf,W,V
O	python run.py q8W path 8 0.3 W 0.37 && python run.py q8V path 8 0.3 V 0.37 && python run.py q8Xf path 8 0.3 Xf 0.37 && python run.py q8Xc path 8 0.3 Xc 0.37 && python run.py z8 seal 8 0.3 W,V,Xf,H
P	python run.py q16W path 16 0.3 W 0.37 && python run.py q16Xf path 16 0.3 Xf 0.37 && python run.py q16V path 16 0.3 V 0.37
