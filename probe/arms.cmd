r1	python t2.py film-disc,film-box,slot,edge,fins 1:2:.5,.5:5:.02,.4:7:.005
r2	python t2.py sealed,closing,birth,long,rotor,posts 1:2:.5,.5:5:.02,.4:7:.005
r3	python t2.py hole,open,fall,slot-turned,rotor-turned 1:2:.5,.5:5:.02,.4:7:.005
c1	python ctl2.py
c2	python ctl3.py
p1	python t3.py film-box 32 16 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p2	python t3.py closing 128 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p3	python t3.py birth 32 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p4	python t3.py rotor 32 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p5	python t3.py posts 32 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p6	python t3.py hole 32 16 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p7	python t3.py open 32 16 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p8	python t3.py fall 32 10 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
p9	python t3.py edge 512 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
