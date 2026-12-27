s1	python scn.py ballspin-dense-c out steps=10 tag=_d1
l1	python scn.py slant-dense-c out steps=5 tag=_d1
b1	python scn.py straight-dense-c out steps=6 tag=_d1
l4	python scn.py slant-dense-c out steps=5 nl=4,4,1 tag=_d4
m1	python scn.py straight-mid-b out steps=4 tag=_d1
r1	python go.py out/r1.json room=ball:3,3,3:3 c=4.14,3,4.52 org=0,0,0 k2=0,1,100,10000 look=8
