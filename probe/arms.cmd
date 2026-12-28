w2f	python att.py out/w2f.json nl=4,1,1 c=1.905,2.07,1.9 dts=.01*20
w2c	python att.py out/w2c.json nl=4,1,1 c=1.905,2.07,1.9 dts=.01*20 carry=1
w2k	python att.py out/w2k.json nl=4,1,1 room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.0001*12
w2r	python att.py out/w2r.json nl=4,1,1 do=rest body=box:1,.03,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=100000,1000000
w2p	python att.py out/w2p.json nl=4,1,1 do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=100000,1000000
