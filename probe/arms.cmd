cg0	python ref.py b=pie,on=vee,ang2=180,gap=.01,sc=.0003,f=.55 > out/cg0_r.txt && python form.py b=pie,on=vee,ang2=180,gap=.01,sc=.0003,cg=1 b=pie,on=vee,ang2=180,gap=.01,sc=.0003,cg=1,rule=sharp > out/cg0.txt
cg1	python ref.py b=box,on=box,ang=30,gap=.01,sc=.0003,f=.55 > out/cg1_r.txt && python form.py b=box,on=box,ang=30,gap=.01,sc=.0003,cg=1 b=box,on=box,ang=30,gap=.01,sc=.0003,cg=1,rule=sharp > out/cg1.txt
cg2	python ref.py b=box,on=box,gap=.001,f=.55 > out/cg2_r.txt && python form.py b=box,on=box,gap=.001,cg=1 b=box,on=box,gap=.001,cg=1,rule=sharp > out/cg2.txt
