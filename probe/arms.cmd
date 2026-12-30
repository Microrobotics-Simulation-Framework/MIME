a0	python tab.py "cell=1/.5,near=1;cell=1/.5,near=2" turn-100 ball-1000 box-1000 turn-1000
a1	python tab.py "cell=1/.5,near=2,cap=4" turn-100 ball-1000 box-1000 turn-1000 squeeze-halves
a2	python tab.py "cell=1/.5,near=1;cell=1/.5,near=2" ball-soft squeeze-halves law-fibre pair
a3	python tab.py "cell=1/.5,near=1;cell=1/.5,near=2" hairpin sheet-dense
a4	python tab.py "cell=1/.5,near=1;cell=1/.5,near=2" joined-dense post
a5	python tab.py "cell=1/.5,near=1;cell=1/.5,near=2" slot notch
a6	python tab.py "cell=.5,near=2,fine=1" hairpin notch round-thin
a7	python own.py out.txt "{'t.5':{'turn':.5},'t1':{},'t2':{'turn':2.},'N3':{'cap':3,'near':2},'N4':{'cap':4,'near':2},'N5':{'cap':5,'near':2},'t1 half':{'h':.5},'t2 half':{'turn':2.,'h':.5},'N3 half':{'cap':3,'near':2,'h':.5},'N4 half':{'cap':4,'near':2,'h':.5}}" rbox_r_.25 box_r
