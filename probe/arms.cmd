y5	python att.py out/y5.json c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.01*12 ladder=2.5
y6	python att.py out/y6.json c=2.5,2,1.5 org=.13,.21,.34 fix=1 start=rest dts=.001*12 ladder=2.5
dropc	python att.py out/dropc.json c=2.5,2,1.5 v=0,0,0 org=.13,.21,.34 free=9000,1830,2437.5,2767.5 load=0,0,-7200,0,0,0 dts=.42*8
dropd	python att.py out/dropd.json c=2.5,2,1.5 v=0,0,0 org=.13,.21,.34 free=9000,1830,2437.5,2767.5 load=0,0,-7200,0,0,0 dts=.46*8
drope	python att.py out/drope.json c=2.5,2,1.5 v=0,0,0 org=.13,.21,.34 free=9000,1830,2437.5,2767.5 load=0,0,-7200,0,0,0 dts=.52*8
lnf	python att.py out/lnf.json body=box:1,.8,.05 rho=10 c=2.5,2,.08 v=0,0,1 dts=.05*16 org=.13,.21,.19
lnc	python att.py out/lnc.json body=box:1,.8,.05 rho=10 c=2.5,2,.08 v=0,0,1 dts=.05*16 org=.13,.21,.19 carry=1
enf	python att.py out/enf.json body=box:1,.8,.05 rho=10 c=2.2,2.07,1.9 v=1,0,0 dts=.05*16 org=0,.21,.34
enc	python att.py out/enc.json body=box:1,.8,.05 rho=10 c=2.2,2.07,1.9 v=1,0,0 dts=.05*16 org=0,.21,.34 carry=1
