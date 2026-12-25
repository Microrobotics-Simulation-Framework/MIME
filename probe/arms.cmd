mwall1	python -W ignore runs.py out/mwall1.json map 1 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p3	python -W ignore runs.py out/mwall0p3.json map 0.3 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p1	python -W ignore runs.py out/mwall0p1.json map 0.1 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p03	python -W ignore runs.py out/mwall0p03.json map 0.03 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p01	python -W ignore runs.py out/mwall0p01.json map 0.01 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p003	python -W ignore runs.py out/mwall0p003.json map 0.003 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p001	python -W ignore runs.py out/mwall0p001.json map 0.001 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mwall0p0001	python -W ignore runs.py out/mwall0p0001.json map 0.0001 0,0.02,0.1,0.3,0.5,0.64,0.9 wall P,one,bub,M,g,g10,gd
mmid1	python -W ignore runs.py out/mmid1.json map 1 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p3	python -W ignore runs.py out/mmid0p3.json map 0.3 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p1	python -W ignore runs.py out/mmid0p1.json map 0.1 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p03	python -W ignore runs.py out/mmid0p03.json map 0.03 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p01	python -W ignore runs.py out/mmid0p01.json map 0.01 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p003	python -W ignore runs.py out/mmid0p003.json map 0.003 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p001	python -W ignore runs.py out/mmid0p001.json map 0.001 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mmid0p0001	python -W ignore runs.py out/mmid0p0001.json map 0.0001 0,0.02,0.1,0.3,0.5,0.64,0.9 mid P,one,bub,M,g,g10,gd
mdist1	python -W ignore runs.py out/mdist1.json map 1,0.1,0.01 0,0.64 wall P,g10 dist
mdist2	python -W ignore runs.py out/mdist2.json map 1,0.1,0.01,0.001 0,0.64 mid P,g10 dist
ref	python -W ignore runs.py out/ref.json ref 1,0.3,0.1,0.03,0.01,0.003,0.001,0.0001
h0p3o0	python -W ignore runs.py out/h0p3o0.json h 0.3 8,16,32,64 P,g,g10 own,fix 0
h0p3o0p64	python -W ignore runs.py out/h0p3o0p64.json h 0.3 8,16,32,64 P,g,g10 own,fix 0.64
h0p1o0	python -W ignore runs.py out/h0p1o0.json h 0.1 8,16,32,64 P,g,g10 own,fix 0
h0p1o0p64	python -W ignore runs.py out/h0p1o0p64.json h 0.1 8,16,32,64 P,g,g10 own,fix 0.64
h0p03o0	python -W ignore runs.py out/h0p03o0.json h 0.03 8,16,32,64 P,g,g10 own,fix 0
h0p03o0p64	python -W ignore runs.py out/h0p03o0p64.json h 0.03 8,16,32,64 P,g,g10 own,fix 0.64
h0p01o0	python -W ignore runs.py out/h0p01o0.json h 0.01 8,16,32,64 P,g,g10 own,fix 0
h0p01o0p64	python -W ignore runs.py out/h0p01o0p64.json h 0.01 8,16,32,64 P,g,g10 own,fix 0.64
g0p1	python -W ignore runs.py out/g0p1.json grade 0.1 0,1,2,3,4,5 P,g,g10 in,on
g0p01	python -W ignore runs.py out/g0p01.json grade 0.01 0,1,2,3,4,5,6,7,8 P,g,g10 in,on
g0p001	python -W ignore runs.py out/g0p001.json grade 0.001 0,1,2,3,4,5,6,7,8,9,10,11 P,g,g10 in,on
i1o0	python -W ignore runs.py out/i1o0.json inert 1 0,1,10,100 P,g10 0
i1o0p64	python -W ignore runs.py out/i1o0p64.json inert 1 0,1,10,100 P,g10 0.64
i0p3o0	python -W ignore runs.py out/i0p3o0.json inert 0.3 0,1,10,100 P,g10 0
i0p3o0p64	python -W ignore runs.py out/i0p3o0p64.json inert 0.3 0,1,10,100 P,g10 0.64
i0p1o0	python -W ignore runs.py out/i0p1o0.json inert 0.1 0,1,10,100 P,g10 0
i0p1o0p64	python -W ignore runs.py out/i0p1o0p64.json inert 0.1 0,1,10,100 P,g10 0.64
i0p03o0	python -W ignore runs.py out/i0p03o0.json inert 0.03 0,1,10,100 P,g10 0
i0p03o0p64	python -W ignore runs.py out/i0p03o0p64.json inert 0.03 0,1,10,100 P,g10 0.64
i0p01o0	python -W ignore runs.py out/i0p01o0.json inert 0.01 0,1,10,100 P,g10 0
i0p01o0p64	python -W ignore runs.py out/i0p01o0p64.json inert 0.01 0,1,10,100 P,g10 0.64
d0a	python -W ignore runs.py out/d0a.json dye 1,0.3,0.1 P,g10 0
d0b	python -W ignore runs.py out/d0b.json dye 0.03,0.01 P,g10 0
d0p64a	python -W ignore runs.py out/d0p64a.json dye 1,0.3,0.1 P,g10 0.64
d0p64b	python -W ignore runs.py out/d0p64b.json dye 0.03,0.01 P,g10 0.64
