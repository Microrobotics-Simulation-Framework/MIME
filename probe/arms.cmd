r8trn-0a	python one.py e.json body=egg half=1,.8,.6 room=round c=3,3.05,2.9 rho=100 turn=0 more=1
r8trn-0b	python one.py b.json body=box rho=1000 turn=half more=0
r8trn-0c	python ref3.py f.npz scene=trnfloor start=soft rho=100 d=.03 g=1.2 hm=.3 dt=.01 T=.2 out=.05 && python run.py trnfloor-100-a f.json steps=1 start=soft again=0 && python run.py round-100-a r.json steps=1 start=soft again=0 skew=seed1 && python run.py trnA-100-a a.json steps=1 start=soft again=0 skew=.4
