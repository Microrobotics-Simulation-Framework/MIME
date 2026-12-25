n101	python fs.py out.jsonl cnt 45 thin,width=.1,tilt=.7,pose=s901,levels=1 thin,width=.02,tilt=.7,pose=s901,levels=1 thin,width=.005,tilt=.7,pose=s901,levels=1 strip,s=1e-06
n102	python fs.py out.jsonl cnt 45 pose,gap=.001,pose=s902,levels=1 pair,gap=.001,ang=.4,pose=s903,levels=1
n103	python fs.py out.jsonl cnt 45 pose,gap=.001,pose=s902,levels=3
n104	python fs.py out.jsonl cnt 45 pair,gap=.001,ang=.4,pose=s903,levels=3
n105	python fs.py out.jsonl cnt 45 line,body=flat:0.0005,delta=0.0071,levels=1 line,body=flat:0.0005,delta=0.0071,levels=3
n106	python fs.py out.jsonl cnt 45 tip,which=notch9,s=3.3e-08 tip,which=corner,s=2.1e-07 tip,which=notch27,s=5.7e-10 pose,gap=1e-05,pose=s904,levels=1
