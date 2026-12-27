g1	python go.py out/g1.json room=box:8,6,6 body=box:1,.8,.6 c=2.45,3.07,.7 org=-.43,-.37,-.31 k2=0,200 look=9
g3	python go.py out/g3.json room=box:8,6,6 body=box:1,.8,.6 c=2.45,3.07,.63 org=-.43,-.37,-.31 k2=0,200 look=9
g4	python go.py out/g4.json room=box:8,6,6 body=box:1,.8,.6 c=2.45,3.07,.61 org=-.43,-.37,-.31 k2=0,200 look=9
p1	python go.py out/p1.json room=box:8,6,6 body=box:1,.8,.05 c=2.45,3.07,2.9 org=-.43,-.37,-.31 k2=0,200 look=9
p2	python go.py out/p2.json room=box:8,6,6 body=box:1,.8,.05 c=2.45,3.07,2.9 w=.2,.3,.4 org=-.43,-.37,-.31 k2=0,200 look=9
s	python scn.py straight-mid-b out steps=3 tag=_pts
b	python go.py out/b.json room=ball:3,3,3:3 c=4.182,3,4.576_4.194,3,4.592 org=0,0,0 k2=0,200 look=9
