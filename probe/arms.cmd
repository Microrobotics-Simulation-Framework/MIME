hf	python att.py out/hf.json c=1.905,2.07,1.9 dts=.01*20 h=.75 org=-.0625,0,0
hc	python att.py out/hc.json c=1.905,2.07,1.9 dts=.01*20 h=.75 org=-.0625,0,0 carry=1
tr75	python att.py out/tr75.json do=rest body=box:1,.03,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000 h=.75
tr60	python att.py out/tr60.json do=rest body=box:1,.03,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000 h=.6
tp75	python att.py out/tp75.json do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000 h=.75
tp60	python att.py out/tp60.json do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000 h=.6
kr	python att.py out/kr.json do=rest body=box:1,.03,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=1000,30000,100000,1000000
kp	python att.py out/kp.json do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=1000,30000,100000,1000000
np	python att.py out/np.json do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,.06 k2=100,10000 ns=11,13
f2d	python att.py out/f2d.json nl=4,1,1 room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest dts=.1*8_.001*8
f2x	python att.py out/f2x.json nl=4,1,1 c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.01*12
f2r	python att.py out/f2r.json nl=4,1,1 do=rest body=box:1,.03,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000
f2p	python att.py out/f2p.json nl=4,1,1 do=rest body=box:1,.8,.03 org=.13,.21,.34 c=2.5,2,1.03 k2=10000
mkr	python mac.py out/mkr.json half=1,.03,.03 gaps=1 k2=1000,30000,100000,1000000 axes=0 lev=8,12,16 d0=.001
mkp	python mac.py out/mkp.json half=1,.8,.03 gaps=1 k2=1000,30000,100000,1000000 axes=0 lev=8,12,16 d0=.001
