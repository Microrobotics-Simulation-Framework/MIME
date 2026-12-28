p1	python att.py out/p1.json do=rest body=box:1,.8,.1 org=.13,.21,.34 cs=2.5,2,1.1_2.5,2,0.2_2.5,2,0.13 k2=0,100,10000
p1n9	python att.py out/p1n9.json do=rest body=box:1,.8,.1 org=.13,.21,.34 cs=2.5,2,1.1_2.5,2,0.2_2.5,2,0.13 k2=0,100,10000 ns=9
mp12	python mac.py out/mp12.json half=1,.8,.1 gaps=1,.1,.03 k2=0,100,10000 axes=2 lev=6,8,12,16 d0=.004
mp10	python mac.py out/mp10.json half=1,.8,.1 gaps=1,.1,.03 k2=0,100,10000 axes=0 lev=6,8,12,16 d0=.004
p2	python att.py out/p2.json do=rest body=box:1,.8,.03 org=.13,.21,.34 cs=2.5,2,1.03_2.5,2,0.13_2.5,2,0.06 k2=0,100,10000
p2n9	python att.py out/p2n9.json do=rest body=box:1,.8,.03 org=.13,.21,.34 cs=2.5,2,1.03_2.5,2,0.13_2.5,2,0.06 k2=0,100,10000 ns=9
mp22	python mac.py out/mp22.json half=1,.8,.03 gaps=1,.1,.03 k2=0,100,10000 axes=2 lev=6,8,12,16 d0=.004
mp20	python mac.py out/mp20.json half=1,.8,.03 gaps=1,.1,.03 k2=0,100,10000 axes=0 lev=6,8,12,16 d0=.004
r1	python att.py out/r1.json do=rest body=box:1,.1,.1 org=.13,.21,.34 cs=2.5,2,1.1_2.5,2,0.2_2.5,2,0.13 k2=0,100,10000
r1n9	python att.py out/r1n9.json do=rest body=box:1,.1,.1 org=.13,.21,.34 cs=2.5,2,1.1_2.5,2,0.2_2.5,2,0.13 k2=0,100,10000 ns=9
mr12	python mac.py out/mr12.json half=1,.1,.1 gaps=1,.1,.03 k2=0,100,10000 axes=2 lev=6,8,12,16 d0=.004
mr10	python mac.py out/mr10.json half=1,.1,.1 gaps=1,.1,.03 k2=0,100,10000 axes=0 lev=6,8,12,16 d0=.004
r2	python att.py out/r2.json do=rest body=box:1,.03,.03 org=.13,.21,.34 cs=2.5,2,1.03_2.5,2,0.13_2.5,2,0.06 k2=0,100,10000
r2n9	python att.py out/r2n9.json do=rest body=box:1,.03,.03 org=.13,.21,.34 cs=2.5,2,1.03_2.5,2,0.13_2.5,2,0.06 k2=0,100,10000 ns=9
mr22	python mac.py out/mr22.json half=1,.03,.03 gaps=1,.1,.03 k2=0,100,10000 axes=2 lev=6,8,12,16 d0=.004
mr20	python mac.py out/mr20.json half=1,.03,.03 gaps=1,.1,.03 k2=0,100,10000 axes=0 lev=6,8,12,16 d0=.004
b	python att.py out/b.json do=rest body=box:.75,.6,.5 org=.13,.21,.34 cs=2.5,2,1.5_2.5,2,0.6_2.5,2,0.53 k2=0,100,10000
bn9	python att.py out/bn9.json do=rest body=box:.75,.6,.5 org=.13,.21,.34 cs=2.5,2,1.5_2.5,2,0.6_2.5,2,0.53 k2=0,100,10000 ns=9
mb2	python mac.py out/mb2.json half=.75,.6,.5 gaps=1,.1,.03 k2=0,100,10000 axes=2 lev=6,8,12,16 d0=.004
mb0	python mac.py out/mb0.json half=.75,.6,.5 gaps=1,.1,.03 k2=0,100,10000 axes=0 lev=6,8,12,16 d0=.004
