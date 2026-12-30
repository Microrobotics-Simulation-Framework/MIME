a0	python own.py out.txt "{'t.5':{'turn':.5},'t1':{},'t2':{'turn':2.},'N3':{'depth':3},'N4':{'depth':4},'N5':{'depth':5},'t.5 half':{'turn':.5,'h':.5},'t1 half':{'h':.5},'t2 half':{'turn':2.,'h':.5},'N3 half':{'depth':3,'h':.5},'N4 half':{'depth':4,'h':.5},'N5 half':{'depth':5,'h':.5}}" rbox_r_.25 box_r
a1	python tab.py cell=1/.5,turn=.5 box post
a2	python tab.py cell=1/.5,turn=2 box post
a3	python tab.py "cell=1/.5,depth=3;cell=1/.5,depth=4;cell=1/.5,depth=5" box post
a4	python tab.py "cell=1/.5,turn=.5;cell=1/.5,turn=2" hairpin
a5	python tab.py "cell=1/.5,depth=3;cell=1/.5,depth=4;cell=1/.5,depth=5" hairpin
a6	python tab.py "cell=1,turn=.5;cell=1,lay=1.5;cell=1,slot=8" sheet-dense
a7	python tab.py "cell=1,slot=8;cell=1,turn=.5,near=1;cell=1,kap=.3" hairpin
