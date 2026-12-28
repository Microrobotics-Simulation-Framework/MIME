s05	python atn.py out/s05.json c=2.5,2,1.3 rho=4000 dts=.05*6
s02	python atn.py out/s02.json c=2.5,2,1.3 rho=4000 dts=.025*8
s01	python atn.py out/s01.json c=2.5,2,1.3 rho=4000 dts=.0125*8
dnf	python atn.py out/dnf.json c=2.5,2,1.3 rho=4000 dts=.05*3_.0125*5 lad=first
dnl	python atn.py out/dnl.json c=2.5,2,1.3 rho=4000 dts=.05*3_.0125*5 lad=least
dnw	python atn.py out/dnw.json c=2.5,2,1.3 rho=4000 dts=.05*3_.0125*5 lad=follow
upf	python atn.py out/upf.json c=2.5,2,1.3 rho=4000 dts=.0125*5_.05*3 lad=first
b5	python atn.py out/b5.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.01*6
b6	python atn.py out/b6.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.001*6
b7	python atn.py out/b7.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.0001*6
bcfirst	python atn.py out/bcfirst.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.1*4_.001*6 lad=first
bcleast	python atn.py out/bcleast.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.1*4_.001*6 lad=least
bcfollow	python atn.py out/bcfollow.json ball=1 c=2,2,2 v=0,0,0 om=0,0,1 start=still dts=.1*4_.001*6 lad=follow
h5	python atn.py out/h5.json c=2.5,2,1.5 hold=1 v=1,0,0 start=still dts=.01*8
h6	python atn.py out/h6.json c=2.5,2,1.5 hold=1 v=1,0,0 start=still dts=.001*8
x025	python atn.py out/x025.json c=2.5,2,1.42 dts=.01*10 off=.13,.21,.025
x25	python atn.py out/x25.json c=2.5,2,1.42 dts=.01*10 off=.13,.21,.25
x5	python atn.py out/x5.json c=2.5,2,1.42 dts=.01*10 off=.13,.21,.5
x75	python atn.py out/x75.json c=2.5,2,1.42 dts=.01*10 off=.13,.21,.75
q4	python atn.py out/q4.json c=2.5,2,1 v=0,0,-3.6 dts=.025*7 sch=1*5_0*2
q4t	python atn.py out/q4t.json c=2.5,2,1 v=0,0,-3.6 rho=7.5 dts=.025*8 sch=1*5_0*3
q5	python atn.py out/q5.json c=2.5,2,1 v=0,0,-3.84 dts=.025*7 sch=1*5_0*2
q5t	python atn.py out/q5t.json c=2.5,2,1 v=0,0,-3.84 rho=7.5 dts=.025*8 sch=1*5_0*3
q6	python atn.py out/q6.json c=2.5,2,1 v=0,0,-3.96 dts=.025*7 sch=1*5_0*2
q6t	python atn.py out/q6t.json c=2.5,2,1 v=0,0,-3.96 rho=7.5 dts=.025*8 sch=1*5_0*3
