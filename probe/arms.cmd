rg1	python atn.py out/rg1.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 reach=9
rg2	python atn.py out/rg2.json do=pose half=1,.03,.03 gaps=1 k2=0,10000 reach=9 least=.0075 ratio=2
rg3	python atn.py out/rg3.json do=pose half=1,.03,.03 gaps=1 k2=0 reach=27 least=.0075 ratio=2
rg4	python atn.py out/rg4.json do=pose half=1,.01,.01 gaps=1 k2=0 reach=27 least=.0025 ratio=2
