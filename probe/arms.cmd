p2a	python atn.py out/p2a.json do=pose c=2.5,2,1.5 offs=.13,.21,0_.13,.21,1e-6_.13,.21,1e-4_.13,.21,1e-2_.13,.21,-1e-4_.13,.21,-1e-2_.13,.21,.1 k2=100000
p2b	python atn.py out/p2b.json do=pose c=2.5,2,1.5 offs=.13,.21,0_.13,.21,1e-6_.13,.21,1e-4_.13,.21,1e-2_.13,.21,-1e-2_.13,.21,.1 k2=0
p3a	python atn.py out/p3a.json do=pose half=1,.8,.1 gaps=1_.1_.03 k2=0,10000
p3b	python atn.py out/p3b.json do=pose half=1,.8,.03 gaps=1_.1_.03 k2=0,10000
p3c	python atn.py out/p3c.json do=pose half=1,.1,.1 gaps=1_.1_.03 k2=0,10000
p3d	python atn.py out/p3d.json do=pose half=1,.03,.03 gaps=1_.1_.03 k2=0,10000
p3e	python atn.py out/p3e.json do=pose half=1,.8,.1 gaps=1 k2=100000 && python atn.py out/p3e2.json do=pose half=1,.8,.03 gaps=1 k2=100000 && python atn.py out/p3e3.json do=pose half=1,.1,.1 gaps=1 k2=100000 && python atn.py out/p3e4.json do=pose half=1,.03,.03 gaps=1 k2=100000
p5a	python atn.py out/p5a.json do=pose gaps=1_.3_.2_.1_.05_.02 k2=0
p5b	python atn.py out/p5b.json do=pose gaps=1_.3_.2_.1_.05_.02 k2=40000
p5c	python atn.py out/p5c.json do=pose gaps=.3_.1_.02 k2=0 ns=7
p5d	python atn.py out/p5d.json do=pose gaps=.1 k2=0 fine=no && python atn.py out/p5d1.json do=pose gaps=.05 deg=1 ax=1,2,3 tensor=0 k2=0 ns=4,7
p5e	python atn.py out/p5e.json do=pose c=2.5,2,1.7 deg=35 ax=1,2,3 tensor=0 k2=0,40000 ns=4
p5f	python atn.py out/p5f.json do=pose c=2.5,2,1.7 deg=35 ax=1,2,3 tensor=0 k2=0 ns=7
p6a	python atn.py out/p6a.json do=pose room=4,4,4 c=2,2,2 degs=10_-10_100_80 k2=0,40000
p6b	python atn.py out/p6b.json do=pose room=4,4,4 c=2,2,2 degs=30_-30_120_60 k2=0,40000
