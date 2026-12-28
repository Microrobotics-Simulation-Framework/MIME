f10	python atn.py out/f10.json free=1 half=1,.1,.8 c=2.5,2,1.9 om=0,0,1 v=0,0,0 dts=.1*6
f03	python atn.py out/f03.json free=1 half=1,.1,.8 c=2.5,2,1.9 om=0,0,1 v=0,0,0 dts=.03*6
f01	python atn.py out/f01.json free=1 half=1,.1,.8 c=2.5,2,1.9 om=0,0,1 v=0,0,0 dts=.01*6
rq4	python atn.py out/rq4.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 least=.0075 ratio=2
rq7	python atn.py out/rq7.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 least=.0075 ratio=2 ns=7
ru7	python atn.py out/ru7.json do=pose half=1,.01,.01 gaps=1 k2=0,10000 least=.0025 ratio=2 ns=7
ru4	python atn.py out/ru4.json do=pose half=1,.01,.01 gaps=1 k2=0 ns=7 && python atn.py out/ru5.json do=pose half=1,.1,.1 gaps=1 k2=0,10000 ns=7 && python atn.py out/ru6.json do=pose half=1,.8,.01 gaps=1 k2=0,10000 ns=7
