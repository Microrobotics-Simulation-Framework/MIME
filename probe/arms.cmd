ra	python run.py ramp ra 0.125 0.125 1e-2,1e-4,1e-6,1e-8,1e-10 0,1,10,100,1e3,1e4,1e6,1e8
rb	python run.py ramp rb 0.0625 0.0625 1e-4,1e-6,1e-8 0,100,1e4
rc	python run.py ramp rc 0.0625 0.125 1e-4,1e-6,1e-8 0,100,1e4
rd	python run.py ramp rd 0.125 0.25 1e-4,1e-6,1e-8 0,100,1e4
m0	python run.py march m0 0.125 0.125 1e-06 0 0.03,0.1,0.3,1,3,10,30,100,300
m1	python run.py march m1 0.125 0.125 1e-08 0 0.03,0.1,0.3,1,3,10,30,100,300
m2	python run.py march m2 0.125 0.125 0.0001 0 0.03,0.1,0.3,1,3,10,30,100,300
m3	python run.py march m3 0.125 0.125 1e-06 100 0.03,0.1,0.3,1,3,10,30,100,300
m4	python run.py march m4 0.125 0.125 1e-06 10000 0.03,0.1,0.3,1,3,10,30,100,300
m5	python run.py march m5 0.125 0.125 1e-08 1e+06 0.03,0.1,0.3,1,3,10,30,100,300
m6	python run.py march m6 0.125 0.125 0.0001 10000 0.03,0.1,0.3,1,3,10,30,100,300
m7	python run.py march m7 0.125 0.125 1e-10 1e+06 0.03,0.1,0.3,1,3,10,30,100,300
mh	python run.py march mh 0.0625 0.0625 1e-6 0 0.1,1,10,100
xw10um	python run.py real xw10um 2.2e+09 0.001 1000 6.25e-07 1e-05 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xw1mm	python run.py real xw1mm 2.2e+09 0.001 1000 6.25e-05 0.001 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xw10cm	python run.py real xw10cm 2.2e+09 0.001 1000 0.00625 0.1 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xa10um	python run.py real xa10um 140000 1.8e-05 1.2 6.25e-07 1e-05 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xa1mm	python run.py real xa1mm 140000 1.8e-05 1.2 6.25e-05 0.001 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xa10cm	python run.py real xa10cm 140000 1.8e-05 1.2 0.00625 0.1 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
xt10um	python run.py real xt10um 2.2e+09 1 1000 6.25e-07 1e-05 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 10000
xt1mm	python run.py real xt1mm 2.2e+09 1 1000 6.25e-05 0.001 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 10000
xt10cm	python run.py real xt10cm 2.2e+09 1 1000 0.00625 0.1 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 10000
sw1mm	python run.py real sw1mm 2.2e+09 0.001 1000 6.25e-05 1e-05 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 0
st1mm	python run.py real st1mm 2.2e+09 1 1000 6.25e-05 1e-05 1e-6,6.25e-6,1.25e-5,2.5e-5,5e-5,1e-4,1e-3,1e-2 10000
born	python run.py born born
en1	python run.py energy en1 1
en2	python run.py energy en2 2
dg8	python run.py digits dg8 0.125
dg16	python run.py digits dg16 0.0625
al0	python run.py ramp2 al0 0
al1	python run.py ramp2 al1 0.02
