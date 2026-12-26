z1	python runs.py film "form='W',h=1.0,npr=0" | tee z1.txt
z2	python runs.py film "form='W',h=0.5,npr=0" | tee z2.txt
m2	python runs.py film "form='W',h=1.0,m=0.25,npr=4" | tee m2.txt
