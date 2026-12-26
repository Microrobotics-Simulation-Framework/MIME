x000a	python -W ignore cross.py 1 edge=0 cut=0 mean=0
x000b	python -W ignore cross.py 0.5 edge=0 cut=0 mean=0
x001a	python -W ignore cross.py 1 edge=0 cut=0 mean=1
x001b	python -W ignore cross.py 0.5 edge=0 cut=0 mean=1
x010a	python -W ignore cross.py 1 edge=0 cut=1 mean=0
x010b	python -W ignore cross.py 0.5 edge=0 cut=1 mean=0
x011a	python -W ignore cross.py 1 edge=0 cut=1 mean=1
x011b	python -W ignore cross.py 0.5 edge=0 cut=1 mean=1
x021a	python -W ignore cross.py 1 edge=0 cut=2 mean=1
x021b	python -W ignore cross.py 0.5 edge=0 cut=2 mean=1
x100a	python -W ignore cross.py 1 edge=1 cut=0 mean=0
x100b	python -W ignore cross.py 0.5 edge=1 cut=0 mean=0
x101a	python -W ignore cross.py 1 edge=1 cut=0 mean=1
x110a	python -W ignore cross.py 1 edge=1 cut=1 mean=0
x111a	python -W ignore cross.py 1 edge=1 cut=1 mean=1
x111b	python -W ignore cross.py 0.5 edge=1 cut=1 mean=1
x121a	python -W ignore cross.py 1 edge=1 cut=2 mean=1
x121b	python -W ignore cross.py 0.5 edge=1 cut=2 mean=1
t1a-side	python -W ignore run1.py cut=1 side 1
t1b-side	python -W ignore run1.py cut=1 side 0.5
t2a-side	python -W ignore run1.py cut=2 side 1
t2b-side	python -W ignore run1.py cut=2 side 0.5
t1a-corner	python -W ignore run1.py cut=1 corner 1
t1b-corner	python -W ignore run1.py cut=1 corner 0.5
t2a-corner	python -W ignore run1.py cut=2 corner 1
t2b-corner	python -W ignore run1.py cut=2 corner 0.5
t1a-disc	python -W ignore run1.py cut=1 disc 1
t1b-disc	python -W ignore run1.py cut=1 disc 0.5
t2a-disc	python -W ignore run1.py cut=2 disc 1
t2b-disc	python -W ignore run1.py cut=2 disc 0.5
t1a-split	python -W ignore run1.py cut=1 split 1
t1b-split	python -W ignore run1.py cut=1 split 0.5
t2a-split	python -W ignore run1.py cut=2 split 1
t2b-split	python -W ignore run1.py cut=2 split 0.5
t1a-along	python -W ignore run1.py cut=1 along 1
t1b-along	python -W ignore run1.py cut=1 along 0.5
t2a-along	python -W ignore run1.py cut=2 along 1
t2b-along	python -W ignore run1.py cut=2 along 0.5
t1a-shift	python -W ignore run1.py cut=1 shift 1
t1b-shift	python -W ignore run1.py cut=1 shift 0.5
t2a-shift	python -W ignore run1.py cut=2 shift 1
t2b-shift	python -W ignore run1.py cut=2 shift 0.5
t1a-rise	python -W ignore run1.py cut=1 rise 1
t1b-rise	python -W ignore run1.py cut=1 rise 0.5
t2a-rise	python -W ignore run1.py cut=2 rise 1
t2b-rise	python -W ignore run1.py cut=2 rise 0.5
t1a-riseplate	python -W ignore run1.py cut=1 riseplate 1
t1b-riseplate	python -W ignore run1.py cut=1 riseplate 0.5
t2a-riseplate	python -W ignore run1.py cut=2 riseplate 1
t2b-riseplate	python -W ignore run1.py cut=2 riseplate 0.5
t1a-room	python -W ignore run1.py cut=1 room 1
t1b-room	python -W ignore run1.py cut=1 room 0.5
t2a-room	python -W ignore run1.py cut=2 room 1
t2b-room	python -W ignore run1.py cut=2 room 0.5
t1a-lift	python -W ignore run1.py cut=1 lift 1
t1b-lift	python -W ignore run1.py cut=1 lift 0.5
t2a-lift	python -W ignore run1.py cut=2 lift 1
t2b-lift	python -W ignore run1.py cut=2 lift 0.5
t1a-gap	python -W ignore run1.py cut=1 gap 1
t1b-gap	python -W ignore run1.py cut=1 gap 0.5
t2a-gap	python -W ignore run1.py cut=2 gap 1
t2b-gap	python -W ignore run1.py cut=2 gap 0.5
t1a-touch	python -W ignore run1.py cut=1 touch 1
t1b-touch	python -W ignore run1.py cut=1 touch 0.5
t2a-touch	python -W ignore run1.py cut=2 touch 1
t2b-touch	python -W ignore run1.py cut=2 touch 0.5
t0a-split	python -W ignore run1.py cut=0 split 1
t0a-along	python -W ignore run1.py cut=0 along 1
t0a-riseplate	python -W ignore run1.py cut=0 riseplate 1
t0a-shift	python -W ignore run1.py cut=0 shift 1
t0a-gap	python -W ignore run1.py cut=0 gap 1
t0a-touch	python -W ignore run1.py cut=0 touch 1
w1a-level	python -W ignore wide.py 1 level:.001,level:.01,level:.1,level:.3,level:.5,level:.7,level:1,level:1.3,level:1.6,level:2 cut=1
w1a-tilt	python -W ignore wide.py 1 tilt:.001,tilt:.01,tilt:.1,tilt:.3,tilt:.5,tilt:.7,tilt:1,tilt:1.3,tilt:1.6,tilt:2 cut=1
w1a-round	python -W ignore wide.py 1 round:.01,round:.03,round:.1,round:.3,round:.5,round:.7,round:1,round:1.3,round:1.6,round:2 cut=1
w1a-plate	python -W ignore wide.py 1 plate:.03,plate:.1,plate:.3,plate:.5,plate:1 cut=1
w1a-thick	python -W ignore wide.py 1 thick:.03,thick:.1,thick:.3,thick:.5,thick:1 cut=1
w1a-nook	python -W ignore wide.py 1 nook:.03,nook:.1,nook:.3,nook:.5 cut=1
d1a	python -W ignore edisc.py 1 cut=1
h1a-gate	python -W ignore hard.py 1 gate:.3,gate:.1,gate:.03,gate:.01,gate:.001 cut=1
h1a-cee	python -W ignore hard.py 1 cee:.3,cee:.1,cee:.03,cee:.01,cee:.001 cut=1
h1a-chamber	python -W ignore hard.py 1 chamber:.3,chamber:.1,chamber:.03,chamber:.01,chamber:.001 cut=1
h1a-pair	python -W ignore hard.py 1 pair:.3,pair:.1,pair:.03,pair:.01,pair:.001 cut=1
w1b-level	python -W ignore wide.py .5 level:.001,level:.01,level:.1,level:.3,level:.5,level:.7,level:1,level:1.3,level:1.6,level:2 cut=1
w1b-tilt	python -W ignore wide.py .5 tilt:.001,tilt:.01,tilt:.1,tilt:.3,tilt:.5,tilt:.7,tilt:1,tilt:1.3,tilt:1.6,tilt:2 cut=1
w1b-round	python -W ignore wide.py .5 round:.01,round:.03,round:.1,round:.3,round:.5,round:.7,round:1,round:1.3,round:1.6,round:2 cut=1
w1b-plate	python -W ignore wide.py .5 plate:.03,plate:.1,plate:.3,plate:.5,plate:1 cut=1
w1b-thick	python -W ignore wide.py .5 thick:.03,thick:.1,thick:.3,thick:.5,thick:1 cut=1
w1b-nook	python -W ignore wide.py .5 nook:.03,nook:.1,nook:.3,nook:.5 cut=1
d1b	python -W ignore edisc.py .5 cut=1
h1b-gate	python -W ignore hard.py .5 gate:.3,gate:.1,gate:.03,gate:.01,gate:.001 cut=1
h1b-cee	python -W ignore hard.py .5 cee:.3,cee:.1,cee:.03,cee:.01,cee:.001 cut=1
h1b-chamber	python -W ignore hard.py .5 chamber:.3,chamber:.1,chamber:.03,chamber:.01,chamber:.001 cut=1
h1b-pair	python -W ignore hard.py .5 pair:.3,pair:.1,pair:.03,pair:.01,pair:.001 cut=1
w2a	python -W ignore wide.py 1 round:.01,round:.03,round:.1,round:.3,round:.5,round:.7,round:1,round:1.3,round:1.6,round:2 cut=2 ; python -W ignore wide.py 1 level:.001,level:.01,level:.1,level:.3,level:.5,level:.7,level:1,level:1.3,level:1.6,level:2 cut=2 ; python -W ignore wide.py 1 plate:.03,plate:.1,plate:.3,plate:.5,plate:1 cut=2
p0	python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=10 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=12 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=14 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=18 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=20 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=0 k=.7 floor=.1 nq=24
p1	python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=10 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=12 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=14 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=18 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=20 ; python -W ignore wide.py 1 plate:.1 edge=0 cut=0 mean=1 k=.7 floor=.1 nq=24
l1	python -W ignore lift.py 1 1e4 .9,.94,.98,.99,.999,1,1.0001,1.001,1.01,1.02,1.06,1.1,1.2 cut=1
l0	python -W ignore lift.py 1 1e4 .98,.99,1,1.01,1.02 cut=1 edge=0
m00-cornera	python -W ignore mvo.py corner 1 16 8 edge=0 mean=0 cut=0
m00-cornerb	python -W ignore mvo.py corner 0.5 16 8 edge=0 mean=0 cut=0
m00-gapa	python -W ignore mvo.py gap 1 16 7 edge=0 mean=0 cut=0
m01-cornera	python -W ignore mvo.py corner 1 16 8 edge=0 mean=1 cut=1
m01-cornerb	python -W ignore mvo.py corner 0.5 16 8 edge=0 mean=1 cut=1
m01-gapa	python -W ignore mvo.py gap 1 16 7 edge=0 mean=1 cut=1
m10-cornera	python -W ignore mvo.py corner 1 16 8 edge=1 mean=0 cut=0
m10-cornerb	python -W ignore mvo.py corner 0.5 16 8 edge=1 mean=0 cut=0
m10-gapa	python -W ignore mvo.py gap 1 16 7 edge=1 mean=0 cut=0
m11-cornera	python -W ignore mvo.py corner 1 16 8 edge=1 mean=1 cut=1
m11-cornerb	python -W ignore mvo.py corner 0.5 16 8 edge=1 mean=1 cut=1
m11-gapa	python -W ignore mvo.py gap 1 16 7 edge=1 mean=1 cut=1
