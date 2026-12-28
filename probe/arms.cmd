c2	python att.py out/c2.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.05*8
c4	python att.py out/c4.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.025*8
c10	python att.py out/c10.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.01*8
k7	python att.py out/k7.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.0001*12
g25	python att.py out/g25.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.001*12 ladder=2.5
g46	python att.py out/g46.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.001*12 ladder=4.64
s0	python att.py out/s0.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.001*8 setk=.001
s25	python att.py out/s25.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.001*8 setk=.001 ladder=3
x4	python att.py out/x4.json c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.1*12
x5	python att.py out/x5.json c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.01*12
x6	python att.py out/x6.json c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.001*12
mx4	python mac.py out/mx4.json half=.75,.6,.5 gaps=1 k2=10000 axes=0 lev=8,12,16 d0=.003 steps=12
mx5	python mac.py out/mx5.json half=.75,.6,.5 gaps=1 k2=100000 axes=0 lev=8,12,16 d0=.001 steps=12
mx6	python mac.py out/mx6.json half=.75,.6,.5 gaps=1 k2=1000000 axes=0 lev=8,12,16 d0=.0005 steps=12
