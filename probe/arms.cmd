q1	python pr.py out.jsonl 45 tip,which=notch9,s=3.3e-08 tip,which=corner,s=2.1e-07 tip,which=notch27,s=5.7e-10 tip,which=notch9,s=6.1e-12
q2	python pr.py out.jsonl 45 tip,which=corner,s=4.4e-09,levels=3 tip,which=notch27,s=8.2e-07,levels=3 strip,s=1e-06 thin,width=.02,tilt=.7,pose=s901,levels=1
q3	python pr.py out.jsonl 45 pose,gap=.001,pose=s902,levels=1 pose,gap=.03,pose=s905,levels=1
q4	python pr.py out.jsonl 45 pose,gap=.001,pose=s902,levels=3
q5	python pr.py out.jsonl 45 pair,gap=.001,ang=.4,pose=s903,levels=1 line,body=flat:0.0005,delta=0.0071,levels=1
q6	python pr.py out.jsonl 45 pose,gap=.001,pose=s906,levels=4
