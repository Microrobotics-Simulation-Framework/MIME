p7a	python atn.py out/p7a.json do=pose gaps=.1 k2=0 fine=no
p7b	python atn.py out/p7b.json do=pose gaps=.05 deg=1 ax=1,2,3 tensor=0 k2=0 ns=4
p7c	python atn.py out/p7c.json do=pose gaps=.05 deg=1 ax=1,2,3 tensor=0 k2=0 ns=5
rg5	python atn.py out/rg5.json do=pose half=1,.03,.03 gaps=1 k2=0 reach=9 least=.0075 ratio=2 ns=5
rg6	python atn.py out/rg6.json do=pose half=1,.01,.01 gaps=1 k2=0 reach=27 least=.0025 ratio=2 ns=5
