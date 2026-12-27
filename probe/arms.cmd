q1	python go.py out/q1.json room=box:8,6,6 body=box:1,.8,.6 c=2.45,3.07,2.9 org=0,0,0 k2=0,200,40000 look=9
q2	python go.py out/q2.json room=box:8,6,6 body=box:1,.8,.6 c=2.45,3.07,2.9 w=0,0,.5235987756 org=0,0,0 k2=0,200,40000 look=9
h1	python go.py out/h1.json room=ball:3,3,3:3 c=3.6,3,3.8;4.14,3,4.52 org=0,0,0 h=.75 k2=0,100,10000
m1	python go.py out/m1.json room=box:8,6,6 body=box:1,.8,.6 c=2.96,3.07,2.9;2.97,3.07,2.9;2.98,3.07,2.9;2.99,3.07,2.9;3.,3.07,2.9;3.01,3.07,2.9;3.02,3.07,2.9;3.03,3.07,2.9;3.04,3.07,2.9 org=0,0,0 k2=200
m2	python go.py out/m2.json room=box:8,6,6 body=box:1,.8,.6 w=0,0,.5235987756 c=2.96,3.07,2.9;2.97,3.07,2.9;2.98,3.07,2.9;2.99,3.07,2.9;3.,3.07,2.9;3.01,3.07,2.9;3.02,3.07,2.9;3.03,3.07,2.9;3.04,3.07,2.9 org=0,0,0 k2=200
m3	python go.py out/m3.json room=ball:3,3,3:3 c=2.96,3.07,2.9;2.97,3.07,2.9;2.98,3.07,2.9;2.99,3.07,2.9;3.,3.07,2.9;3.01,3.07,2.9;3.02,3.07,2.9;3.03,3.07,2.9;3.04,3.07,2.9 org=0,0,0 k2=200
f1	python go.py out/f1.json do=march room=ball:3,3,3:3 c=2.5,3,3.1 org=0,0,0 rho=10 dt=.05 steps=30 free=83.776,33.51,33.51,33.51 load=150,0,-40,0,30,0
f2	python go.py out/f2.json do=march room=ball:3,3,3:3 c=2.5,3,3.1 org=0,0,0 rho=10 dt=.05 steps=30 free=83.776,33.51,33.51,33.51 load=0,0,0,0,0,0 at0=1,.3,0,0,0,1
c1	python scn.py ballspin-dense-c out
c2	python scn.py ballcar-mid-b out
