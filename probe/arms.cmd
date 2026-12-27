b0	python go.py out/b0.json room=ball:3,3,3:3 c=3,3,3 org=0,0,0 k2=0,1,100,10000 n=6 look=8
b1	python go.py out/b1.json room=ball:3,3,3:3 c=3.6,3,3.8 org=0,0,0 k2=0,1,100,10000 n=6 look=8
b2	python go.py out/b2.json room=ball:3,3,3:3 c=4.14,3,4.52 org=0,0,0 k2=0,1,100,10000 n=6 look=8
b0t	python go.py out/b0t.json room=ball:3,3,3:3 c=3,3,3 org=0,0,0 k2=1,100,10000,40000 n=6 nl=10 look=8
b2t	python go.py out/b2t.json room=ball:3,3,3:3 c=4.14,3,4.52 org=0,0,0 k2=1,100,10000 n=6 nl=10 look=8
s0	python scn.py straight-dense-c out steps=6 n=6 nl=0 tag=_nl0
s4	python scn.py straight-dense-c out steps=6 n=6 nl=4 tag=_nl4
t4	python scn.py turned-dense-c out steps=3 n=6 nl=4 tag=_nl4
