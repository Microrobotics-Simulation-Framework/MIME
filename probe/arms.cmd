s060	python fs.py out.jsonl run 45 strip,s=6.42e-11 strip,s=1.594e-09 strip,s=7.177e-09 strip,s=3.195e-06 strip,s=2.581e-12 strip,s=9.256e-08
s061	python fs.py out.jsonl run 45 strip,s=1.09e-07 strip,s=2.097e-12 strip,s=4.441e-08 strip,s=2.233e-07 strip,s=1.477e-06 strip,s=3.123e-07
s062	python fs.py out.jsonl run 45 strip,s=8.842e-10,levels=3 strip,s=6.759e-08,levels=3 strip,s=6.506e-06,levels=3 strip,s=9.24e-12,levels=3
s063	python fs.py out.jsonl run 45 thin,width=.1,tilt=1.012,pose=s84,levels=1 thin,width=.02,tilt=0.822,pose=s85,levels=1 thin,width=.005,tilt=0.193,pose=s86,levels=1
s064	python fs.py out.jsonl run 45 thin,width=.1,tilt=0.460,pose=s87,levels=4 thin,width=.02,tilt=1.351,pose=s88,levels=4 thin,width=.005,tilt=1.108,pose=s89,levels=4
s065	python fs.py out.jsonl run 45 vertex,s=0.000102,phi=1.089,gap=.1 vertex,s=-2.71e-06,phi=0.765,gap=.1 vertex,s=2.31e-10,phi=1.082,gap=.1 vertex,s=-0.000856,phi=0.636,gap=.1
s066	python fs.py out.jsonl run 45 vertex,s=8.87e-07,phi=0.950,gap=.01,levels=3 vertex,s=-2.48e-10,phi=0.685,gap=.01,levels=3 vertex,s=3.97e-10,phi=0.439,gap=.01,levels=3 vertex,s=-2.75e-06,phi=0.271,gap=.01,levels=3
s067	python fs.py out.jsonl run 45 stiff,factor=1e3,where=far,gap=.03,pose=s90 stiff,factor=1e3,where=near,gap=.03,pose=s91 stiff,factor=1e6,where=far,gap=.03,pose=s92 stiff,factor=1e6,where=near,gap=.03,pose=s93 stiff,factor=1e9,where=far,gap=.03,pose=s94 stiff,factor=1e9,where=near,gap=.03,pose=s95
c068	python fs.py out.jsonl run 45 tip,which=corner,s=1.875e-08,levels=1 tip,which=corner,s=2.18e-06,levels=1 tip,which=corner,s=0.0001435,levels=1 tip,which=corner,s=8.128e-11,levels=3 tip,which=corner,s=1.177e-11,levels=3 tip,which=corner,s=3.389e-06,levels=3
c069	python fs.py out.jsonl run 45 tip,which=notch27,s=1.481e-05,levels=1 tip,which=notch27,s=2.068e-07,levels=1 tip,which=notch27,s=5.16e-08,levels=1 tip,which=notch27,s=1.558e-09,levels=3 tip,which=notch27,s=5.376e-05,levels=3 tip,which=notch27,s=5.749e-08,levels=3
c070	python fs.py out.jsonl run 45 tip,which=notch9,s=2.523e-10,levels=1 tip,which=notch9,s=1.306e-06,levels=1 tip,which=notch9,s=3.575e-09,levels=1 tip,which=notch9,s=2.332e-05,levels=3 tip,which=notch9,s=1.859e-05,levels=3 tip,which=notch9,s=0.0005704,levels=3
r071	python fs.py out.jsonl run 45 pose,gap=.3,pose=s96,levels=4 pose,gap=.3,pose=s97,levels=6
r073	python fs.py out.jsonl run 45 pose,gap=2,pose=s100,levels=4 pose,gap=2,pose=s101,levels=6
r074	python fs.py out.jsonl run 45 pose,gap=.1,pose=s102,levels=5
r075	python fs.py out.jsonl run 45 pose,gap=.01,pose=s103,levels=1,load=random pose,gap=.01,pose=s104,levels=3,load=random pose,gap=.001,pose=s105,levels=1,load=random pose,gap=.001,pose=s106,levels=3,load=random
