zlevel	python -W ignore err.py Z 0 level:1,level:.1,level:.01 4,2.8,2,1.4,1,.7,.5 plus ; python -W ignore err.py Z 0 level:1,level:.1,level:.01 .35,.25 plus
zturn	python -W ignore err.py Z 0 turn:1,turn:.1,turn:.01 4,2.8,2,1.4,1,.7,.5 plus ; python -W ignore err.py Z 0 turn:1,turn:.1,turn:.01 .35,.25 plus
zdisc	python -W ignore err.py Z 0 disc:1,disc:.1,disc:.01 4,2.8,2,1.4,1,.7,.5 plus ; python -W ignore err.py Z 0 disc:1,disc:.1,disc:.01 .35,.25 plus
zplate	python -W ignore err.py Z 0 plate:1,plate:.1,plate:.01 4,2.8,2,1.4,1,.7,.5 plus ; python -W ignore err.py Z 0 plate:1,plate:.1,plate:.01 .35,.25 plus
ztwo	python -W ignore err.py Z 0 two:1,two:.1,two:.01 4,2.8,2,1.4,1,.7,.5 plus ; python -W ignore err.py Z 0 two:1,two:.1,two:.01 .35 plus
vp	python -W ignore err.py V 0 plate:1,plate:.1,two:.1 1,.5,.25 plus
pp	python -W ignore err.py P 0 plate:1,plate:.1,two:.1,level:.1 1,.5,.25 plus
m1	python -W ignore pts.py plate:.1 1 1 10,7,6 14,10,9 ; python -W ignore pts.py plate:.1 0.7 5 10,7,6 14,10,9 ; python -W ignore pts.py plate:.1 0.7 2 10,7,6 14,10,9 ; python -W ignore pts.py plate:.1 0.5 2 10,7,6 14,10,9 ; python -W ignore pts.py plate:.1 0.5 3 10,7,6 14,10,9 ; python -W ignore pts.py plate:.1 0.35 3 10,7,6 14,10,9
