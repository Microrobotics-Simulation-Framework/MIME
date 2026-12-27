r10	python scn.py straight-mid-b out steps=3 ridge=1e-10 tag=_r10
r11	python scn.py straight-mid-b out steps=3 ridge=1e-11 tag=_r11
r12	python scn.py straight-mid-b out steps=3 ridge=1e-12 tag=_r12
r13	python scn.py straight-mid-b out steps=3 ridge=1e-13 tag=_r13
b0	python go.py out/b0.json room=ball:3,3,3:3 c=3,3,3 org=0,0,0 k2=0,1,100,10000
b1	python go.py out/b1.json room=ball:3,3,3:3 c=3.6,3,3.8 org=0,0,0 k2=0,1,100,10000 look=9
b2	python go.py out/b2.json room=ball:3,3,3:3 c=4.14,3,4.52 org=0,0,0 k2=0,1,100,10000 look=9
