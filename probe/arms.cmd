w8	python run.py pose out/a.json 8 0-42 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_0	python run.py pose out/a.json 16 0-7 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_1	python run.py pose out/a.json 16 7-14 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_2	python run.py pose out/a.json 16 14-21 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_3	python run.py pose out/a.json 16 21-28 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_4	python run.py pose out/a.json 16 28-35 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
w16_5	python run.py pose out/a.json 16 35-42 p,d:0.001,d:0.003,d:0.01 3 star,poly3,poly5
wlay	python run.py layer out/a.json 8 0.3,0.1,1e-2,1e-3,1e-4,1e-5,1e-7,1e-9 p,d:0.001,d:0.003,d:0.01,d:0.1 3 star,poly3,poly5
wlcor	python run.py lcorn out/a.json 8 0.3,0.1,1e-2,1e-3,1e-5,1e-7 p,d:0.001,d:0.003,d:0.01,d:0.1 3 star,poly3,poly5
wfilm	python run.py film out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.001,d:0.003,d:0.01,d:0.1 3 star,poly3,poly5
wslot	python run.py slot out/a.json 8 1,0.6,0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.001,d:0.003,d:0.01,d:0.1 3 star,poly3,poly5
wlong	python run.py slot out/a.json 16 0.3,0.1,0.03,0.01,0.003,0.001 p,d:0.001,d:0.003,d:0.01,d:0.1 3 star,poly3,poly5 0.35
wl2	python run.py slot out/a.json 16 0.03,0.003 p,d:0.01,d:0.1 3 star,poly3,poly5 0.2
p32_0	python run.py pose out/a.json 32 0-14 p,d:0.001,d:0.01,d:0.1,r:0.1 3
p32_1	python run.py pose out/a.json 32 14-28 p,d:0.001,d:0.01,d:0.1,r:0.1 3
p32_2	python run.py pose out/a.json 32 28-42 p,d:0.001,d:0.01,d:0.1,r:0.1 3
fg32	python run.py film out/a.json 32 -0.0125,-0.004 p,d:0.01,d:0.1 3
fg64	python run.py film out/a.json 64 -0.0125,-0.004 p,d:0.01,d:0.1 3
sg32	python run.py slot out/a.json 32 -0.05,-0.025,-0.0125 p,d:0.01,d:0.1 3
sg64	python run.py slot out/a.json 64 -0.05,-0.025,-0.0125 p,d:0.01,d:0.1 3
wb	python run.py birth out/a.json 8 0-30 p,d:0.001,d:0.01 3 1e-6
