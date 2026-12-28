lb1m2	python run.py out/r.json scene=straight-mid-b t=.05 org=-.43,-.37,-.31 kinds=B:1 k2=0,200,40000 m=2
lb15m2	python run.py out/r.json scene=straight-mid-b t=.05 org=-.43,-.37,-.31 kinds=B:1.5 k2=0,200,40000 m=2
lc1m2	python run.py out/r.json scene=straight-mid-b t=.05 org=-.43,-.37,-.31 kinds=C:1 k2=0,200,40000 m=2
lc15m2	python run.py out/r.json scene=straight-mid-b t=.05 org=-.43,-.37,-.31 kinds=C:1.5 k2=0,200,40000 m=2
tb1m2	python run.py out/r.json scene=turned-mid-b t=.05 org=-.43,-.37,-.31 kinds=B:1 k2=0,200,40000 m=2
tb15m2	python run.py out/r.json scene=turned-mid-b t=.05 org=-.43,-.37,-.31 kinds=B:1.5 k2=0,200,40000 m=2
tc1m2	python run.py out/r.json scene=turned-mid-b t=.05 org=-.43,-.37,-.31 kinds=C:1 k2=0,200,40000 m=2
tc15m2	python run.py out/r.json scene=turned-mid-b t=.05 org=-.43,-.37,-.31 kinds=C:1.5 k2=0,200,40000 m=2
cb1m2	python run.py out/r.json room=ball:3,3,3:3 c=3,3,3 kinds=B:1 k2=0,100,10000 m=2
gb1m2	python run.py out/r.json room=ball:3,3,3:3 c=3.6,3,3.8 kinds=B:1 k2=0,100,10000 m=2
wb1m2	python run.py out/r.json room=ball:5,5,5:5 c=5,5,5 kinds=B:1 k2=0,100,10000 m=2
lb1m2n9	python run.py out/r.json scene=straight-mid-b t=.05 org=-.43,-.37,-.31 kinds=B:1 k2=0 m=2 n=9
mlb1m2	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.6 c=2.32,3.07,2.9 w=0,0,0 d=1,.3,.2 org=-.43,-.37,-.31 kinds=B:1 k2=200 m=2 shift=-0.04,-0.03,-0.02,-0.01,0.00,0.01,0.02,0.03,0.04
mlc1m2	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.6 c=2.32,3.07,2.9 w=0,0,0 d=1,.3,.2 org=-.43,-.37,-.31 kinds=C:1 k2=200 m=2 shift=-0.04,-0.03,-0.02,-0.01,0.00,0.01,0.02,0.03,0.04
mtb1m2	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.6 c=2.32,3.07,2.9 w=0,0,.5235987756 d=1,.3,.2 org=-.43,-.37,-.31 kinds=B:1 k2=200 m=2 shift=-0.04,-0.03,-0.02,-0.01,0.00,0.01,0.02,0.03,0.04
mtc1m2	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.6 c=2.32,3.07,2.9 w=0,0,.5235987756 d=1,.3,.2 org=-.43,-.37,-.31 kinds=C:1 k2=200 m=2 shift=-0.04,-0.03,-0.02,-0.01,0.00,0.01,0.02,0.03,0.04
