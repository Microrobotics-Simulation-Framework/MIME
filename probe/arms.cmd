qa	python atn.py out/qa.json c=2.5,2,.6 v=0,0,-2 dts=.025*5 sch=1_0*4 start=still
qb	python atn.py out/qb.json c=2.5,2,.6 v=0,0,-2 dts=.025*5 sch=1_0*4 start=still n=6
qc	python atn.py out/qc.json c=2.5,2,.6 v=0,0,-2 dts=.025*5 sch=1_0*4 start=still ratio=2
qd	python atn.py out/qd.json c=2.5,2,.6 v=0,0,-2 dts=.025*5 sch=1_0*4 start=still h=.5
q4l	python atn.py out/q4l.json c=2.5,2,1 v=0,0,-3.6 dts=.025*9 sch=1*5_0*4
tqa	python zmove.py out/tqa.json z=.6 rho=1000 dts=.025*5 sch=1_0*4 v=-2 start=still lev=8,12,16 d0=.002
