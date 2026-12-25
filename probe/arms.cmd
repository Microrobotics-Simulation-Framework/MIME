p64_0	python run.py pose out/a.json 64 0-7 p,d:0.001,d:0.01,d:0.1 3
p64_1	python run.py pose out/a.json 64 7-14 p,d:0.001,d:0.01,d:0.1 3
p64_2	python run.py pose out/a.json 64 14-21 p,d:0.001,d:0.01,d:0.1 3
p64_3	python run.py pose out/a.json 64 21-28 p,d:0.001,d:0.01,d:0.1 3
p64_4	python run.py pose out/a.json 64 28-35 p,d:0.001,d:0.01,d:0.1 3
p64_5	python run.py pose out/a.json 64 35-42 p,d:0.001,d:0.01,d:0.1 3
ref0	python ref2.py out/a.json 100-114
ref1	python ref2.py out/a.json 114-128
ref2	python ref2.py out/a.json 128-142
f8	python run.py pose out/a.json 8 100-142 p,d:0.01 3 star,poly3,poly5
f16_0	python run.py pose out/a.json 16 100-111 p,d:0.01 3 star,poly3,poly5
f16_1	python run.py pose out/a.json 16 111-122 p,d:0.01 3 star,poly3,poly5
f16_2	python run.py pose out/a.json 16 122-133 p,d:0.01 3 star,poly3,poly5
f16_3	python run.py pose out/a.json 16 133-142 p,d:0.01 3 star,poly3,poly5
f32_0	python run.py pose out/a.json 32 100-121 p,d:0.01 3
f32_1	python run.py pose out/a.json 32 121-142 p,d:0.01 3
b8	python run.py birth out/a.json 8 45-91 p,d:0.01,a:0.001 3 1e-6,1e-7
b16	python run.py birth out/a.json 16 30-46 p,d:0.01,a:0.001 3 1e-6,1e-7
