ref0	python ref2.py out/a.json 0-14
ref1	python ref2.py out/a.json 14-28
ref2	python ref2.py out/a.json 28-42
mfs	python run.py mfs out/a.json 0.2,0.125,0.09,0.0625,0.045,0.03,0.02,0.014
p8_0	python run.py pose out/a.json 8 0-21 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
p8_1	python run.py pose out/a.json 8 21-42 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
p16_0	python run.py pose out/a.json 16 0-6 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_1	python run.py pose out/a.json 16 6-12 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_2	python run.py pose out/a.json 16 12-18 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_3	python run.py pose out/a.json 16 18-24 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_4	python run.py pose out/a.json 16 24-30 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_5	python run.py pose out/a.json 16 30-36 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p16_6	python run.py pose out/a.json 16 36-42 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3
p32_0	python run.py pose out/a.json 32 0-14 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
p32_1	python run.py pose out/a.json 32 14-28 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
p32_2	python run.py pose out/a.json 32 28-42 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
q8	python run.py pose out/a.json 8 0-42 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 star,poly3
q16	python run.py pose out/a.json 16 0-42 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1
q32_0	python run.py pose out/a.json 32 0-21 p,d:0.01,d:0.1,r:0.1 1
q32_1	python run.py pose out/a.json 32 21-42 p,d:0.01,d:0.1,r:0.1 1
b1	python run.py birth out/a.json 8 0-30 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 1e-4,1e-5,1e-6
b16_1	python run.py birth out/a.json 16 30-45 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 1e-5,1e-6
flat1	python run.py birth out/a.json 8 100-110 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 1e-5,1e-6
lay1	python run.py layer out/a.json 8 0.3,0.1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 star,poly3,diag
lcor1	python run.py lcorn out/a.json 8 0.3,0.1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 star,poly3,diag
film1	python run.py film out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 star,poly3,diag
slot1	python run.py slot out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 1 star,poly3,diag
b3	python run.py birth out/a.json 8 0-30 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 1e-4,1e-5,1e-6
b16_3	python run.py birth out/a.json 16 30-45 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 1e-5,1e-6
flat3	python run.py birth out/a.json 8 100-110 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 1e-5,1e-6
lay3	python run.py layer out/a.json 8 0.3,0.1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
lcor3	python run.py lcorn out/a.json 8 0.3,0.1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
film3	python run.py film out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
slot3	python run.py slot out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3 star,poly3,diag
lay16	python run.py layer out/a.json 16 0.1,1e-3,1e-6,1e-9 p,d:0.1,r:0.1 3 star,poly3
long	python run.py slot out/a.json 16 0.3,0.03,0.003 p,d:0.1,r:0.1,a:0.001 3 star,poly3 0.35
film16	python run.py film out/a.json 16 1,0.3,0.1,0.01 p,d:0.1,r:0.1 3 star,poly3
fg8	python run.py film out/a.json 8 -0.0625,-0.03,-0.0125,-0.004 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
fg16	python run.py film out/a.json 16 -0.0625,-0.03,-0.0125,-0.004 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
fg32	python run.py film out/a.json 32 -0.0625,-0.03,-0.0125,-0.004 p,d:0.01,d:0.1,d:1,r:0.1,a:0.001 3
s32_0	python run.py pose out/a.json 32 0-1 p,d:0.1,r:0.1 3 star,poly3
s32_1	python run.py pose out/a.json 32 1-2 p,d:0.1,r:0.1 3 star,poly3
p64_0	python run.py pose out/a.json 64 0-7 p,d:0.01,d:0.1,r:0.1 3
p64_1	python run.py pose out/a.json 64 7-14 p,d:0.01,d:0.1,r:0.1 3
p64_2	python run.py pose out/a.json 64 14-21 p,d:0.01,d:0.1,r:0.1 3
p64_3	python run.py pose out/a.json 64 21-28 p,d:0.01,d:0.1,r:0.1 3
p64_4	python run.py pose out/a.json 64 28-35 p,d:0.01,d:0.1,r:0.1 3
p64_5	python run.py pose out/a.json 64 35-42 p,d:0.01,d:0.1,r:0.1 3
