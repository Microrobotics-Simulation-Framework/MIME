jf0	python form.py b=pie,on=vee,ang2=180,gap=.01,sc=.0003,lv=.5,cg=2,joint=1 > out/jf0.txt
jf1	python form.py b=pie,on=vee,ang2=180,gap=.01,sc=.0003,lv=.5,cg=2,joint=1,rule=sharp > out/jf1.txt
flat	python form.py b=box,on=box,gap=.001,cg=2,joint=1 b=box,on=box,gap=.001,cg=2,joint=1,rule=sharp > out/flat.txt
