s4	python scn.py ballspin-dense-c out steps=10 tag=_n4
s1	python scn.py ballspin-dense-c out steps=10 nl=4,1 tag=_n1
b4	python scn.py straight-dense-c out steps=8 tag=_n4
b1	python scn.py straight-dense-c out steps=8 nl=4,1 tag=_n1
l4	python scn.py slant-dense-c out steps=4 tag=_n4
c4	python scn.py ballcar-dense-c out steps=6 tag=_n4
r4	python go.py out/r4.json room=ball:3,3,3:3 c=4.14,3,4.52 org=0,0,0 k2=0,1,100,10000 look=8
