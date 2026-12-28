w20	python atn.py out/w.json room=4,4,4 c=2,2,2 v=0,0,0 om=0,0,1 deg=20 dts=.025*5
w110	python atn.py out/w.json room=4,4,4 c=2,2,2 v=0,0,0 om=0,0,1 deg=110 dts=.025*5
wm20	python atn.py out/w.json room=4,4,4 c=2,2,2 v=0,0,0 om=0,0,-1 deg=-20 dts=.025*5
wm70	python atn.py out/w.json room=4,4,4 c=2,2,2 v=0,0,0 om=0,0,-1 deg=70 dts=.025*5
q5h	python atn.py out/q5h.json c=2.5,2,1 v=0,0,-3.84 rho=7.5 dts=.025*7 sch=1*5_0*2 h=.5
bi	python bspin.py out/bi5.json 5 4 10 30 && python bspin.py out/bi6.json 5 5 10 30
r7	python atn.py out/r7.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 ns=7
rl	python atn.py out/rl.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 least=.015625
r2	python atn.py out/r2.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 ratio=2
rh	python atn.py out/rh.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 h=.5
r01	python atn.py out/r01.json do=pose half=1,.01,.01 gaps=1 k2=0,10000 && python atn.py out/p01.json do=pose half=1,.8,.01 gaps=1 k2=0,10000
mr01	python mac.py out/mr01.json half=1,.01,.01 gaps=1 k2=0,10000 axes=0,2 lev=8,12,16 d0=.001 && python mac.py out/mp01.json half=1,.8,.01 gaps=1 k2=0,10000 axes=0,2 lev=8,12,16 d0=.001
