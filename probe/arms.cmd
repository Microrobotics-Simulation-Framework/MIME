ta-side	python -W ignore run1.py - side 1
tb-side	python -W ignore run1.py - side 0.5
ta-corner	python -W ignore run1.py - corner 1
tb-corner	python -W ignore run1.py - corner 0.5
ta-disc	python -W ignore run1.py - disc 1
tb-disc	python -W ignore run1.py - disc 0.5
ta-split	python -W ignore run1.py - split 1
tb-split	python -W ignore run1.py - split 0.5
ta-along	python -W ignore run1.py - along 1
tb-along	python -W ignore run1.py - along 0.5
ta-shift	python -W ignore run1.py - shift 1
tb-shift	python -W ignore run1.py - shift 0.5
ta-rise	python -W ignore run1.py - rise 1
tb-rise	python -W ignore run1.py - rise 0.5
ta-riseplate	python -W ignore run1.py - riseplate 1
tb-riseplate	python -W ignore run1.py - riseplate 0.5
ta-room	python -W ignore run1.py - room 1
tb-room	python -W ignore run1.py - room 0.5
ta-lift	python -W ignore run1.py - lift 1
tb-lift	python -W ignore run1.py - lift 0.5
ta-gap	python -W ignore run1.py - gap 1
tb-gap	python -W ignore run1.py - gap 0.5
ta-touch	python -W ignore run1.py - touch 1
tb-touch	python -W ignore run1.py - touch 0.5
tc-split	python -W ignore run1.py fixed=0 split 1
tc-along	python -W ignore run1.py fixed=0 along 1
tc-riseplate	python -W ignore run1.py fixed=0 riseplate 1
tc-room	python -W ignore run1.py fixed=0 room 1
te-riseplate	python -W ignore run1.py edge=0 riseplate 1
te-room	python -W ignore run1.py edge=0 room 1
te-lift	python -W ignore run1.py edge=0 lift 1
w1a-level	python -W ignore wide.py 1 level:.001,level:.01,level:.1,level:.3,level:.5,level:.7,level:1,level:1.3,level:1.6,level:2
w1a-tilt	python -W ignore wide.py 1 tilt:.001,tilt:.01,tilt:.1,tilt:.3,tilt:.5,tilt:.7,tilt:1,tilt:1.3,tilt:1.6,tilt:2
w1a-round	python -W ignore wide.py 1 round:.01,round:.03,round:.1,round:.3,round:.5,round:.7,round:1,round:1.3,round:1.6,round:2
w1a-plate	python -W ignore wide.py 1 plate:.03,plate:.1,plate:.3,plate:.5,plate:1
w1a-thick	python -W ignore wide.py 1 thick:.03,thick:.1,thick:.3,thick:.5,thick:1
w1a-nook	python -W ignore wide.py 1 nook:.03,nook:.1,nook:.3,nook:.5
d1a	python -W ignore edisc.py 1
h1a-gate	python -W ignore hard.py 1 gate:.3,gate:.1,gate:.03,gate:.01,gate:.001
h1a-cee	python -W ignore hard.py 1 cee:.3,cee:.1,cee:.03,cee:.01,cee:.001
h1a-chamber	python -W ignore hard.py 1 chamber:.3,chamber:.1,chamber:.03,chamber:.01,chamber:.001
h1a-pair	python -W ignore hard.py 1 pair:.3,pair:.1,pair:.03,pair:.01,pair:.001
w1b-level	python -W ignore wide.py .5 level:.001,level:.01,level:.1,level:.3,level:.5,level:.7,level:1,level:1.3,level:1.6,level:2
w1b-tilt	python -W ignore wide.py .5 tilt:.001,tilt:.01,tilt:.1,tilt:.3,tilt:.5,tilt:.7,tilt:1,tilt:1.3,tilt:1.6,tilt:2
w1b-round	python -W ignore wide.py .5 round:.01,round:.03,round:.1,round:.3,round:.5,round:.7,round:1,round:1.3,round:1.6,round:2
w1b-plate	python -W ignore wide.py .5 plate:.03,plate:.1,plate:.3,plate:.5,plate:1
w1b-thick	python -W ignore wide.py .5 thick:.03,thick:.1,thick:.3,thick:.5,thick:1
w1b-nook	python -W ignore wide.py .5 nook:.03,nook:.1,nook:.3,nook:.5
d1b	python -W ignore edisc.py .5
h1b-gate	python -W ignore hard.py .5 gate:.3,gate:.1,gate:.03,gate:.01,gate:.001
h1b-cee	python -W ignore hard.py .5 cee:.3,cee:.1,cee:.03,cee:.01,cee:.001
h1b-chamber	python -W ignore hard.py .5 chamber:.3,chamber:.1,chamber:.03,chamber:.01,chamber:.001
h1b-pair	python -W ignore hard.py .5 pair:.3,pair:.1,pair:.03,pair:.01,pair:.001
w9a-pts	python -W ignore wide.py 1 level:.3,level:.001,tilt:.01,tilt:1,round:.1,plate:.1,plate:1,nook:.1 nt=9 ; python -W ignore hard.py 1 gate:.1,cee:.1,chamber:.01,pair:.03 nt=9 ; python -W ignore edisc.py 1 nt=9
l1	python -W ignore lift.py 1 1e4 .9,.94,.98,.99,.999,1,1.0001,1.001,1.01,1.02,1.06,1.1,1.2
n0	python -W ignore dense.py side .5 1,.5,.25 edge=0 ; python -W ignore dense.py lift .5 1,.5,.25 edge=0
n1	python -W ignore dense.py side .5 1,.5,.25 edge=1 ; python -W ignore dense.py lift .5 1,.5,.25 edge=1
