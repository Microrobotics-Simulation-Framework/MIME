b24	python move.py out.jsonl mode=throw,eps=1e-5,h=0.125,steps=100,f32=0 mode=throw,eps=1e-6,h=0.125,steps=100,f32=0
b25	python move.py out.jsonl mode=throw,eps=1e-5,h=0.125,steps=100,f32=1 mode=throw,eps=1e-6,h=0.125,steps=100,f32=1
b26	python move.py out.jsonl mode=throw,eps=1e-8,h=0.125,steps=100,f32=0 mode=throw,eps=1e-10,h=0.125,steps=100,f32=0
b27	python move.py out.jsonl mode=throw,eps=1e-8,h=0.125,steps=100,f32=1 mode=throw,eps=1e-10,h=0.125,steps=100,f32=1
b28	python move.py out.jsonl mode=throw,eps=0,h=0.25,steps=100 mode=throw,eps=1e-3,h=0.25,steps=100 mode=throw,eps=1e-6,h=0.25,steps=100
b29	python move.py out.jsonl mode=free,eps=0,h=0.125,steps=126,f32=0 mode=free,eps=1e-2,h=0.125,steps=126,f32=0
b30	python move.py out.jsonl mode=free,eps=0,h=0.125,steps=126,f32=1 mode=free,eps=1e-2,h=0.125,steps=126,f32=1
b31	python move.py out.jsonl mode=free,eps=1e-3,h=0.125,steps=126,f32=0 mode=free,eps=1e-4,h=0.125,steps=126,f32=0
b32	python move.py out.jsonl mode=free,eps=1e-3,h=0.125,steps=126,f32=1 mode=free,eps=1e-4,h=0.125,steps=126,f32=1
b33	python move.py out.jsonl mode=free,eps=1e-5,h=0.125,steps=126,f32=0 mode=free,eps=1e-6,h=0.125,steps=126,f32=0
b34	python move.py out.jsonl mode=free,eps=1e-5,h=0.125,steps=126,f32=1 mode=free,eps=1e-6,h=0.125,steps=126,f32=1
b35	python move.py out.jsonl mode=free,eps=1e-8,h=0.125,steps=126,f32=0 mode=free,eps=1e-10,h=0.125,steps=126,f32=0
b36	python move.py out.jsonl mode=free,eps=1e-8,h=0.125,steps=126,f32=1 mode=free,eps=1e-10,h=0.125,steps=126,f32=1
b37	python move.py out.jsonl mode=free,eps=0,h=0.25,steps=126 mode=free,eps=1e-3,h=0.25,steps=126 mode=free,eps=1e-6,h=0.25,steps=126
b38	python move.py out.jsonl mode=throw,eps=0,h=0.0625,steps=100
b39	python move.py out.jsonl mode=throw,eps=1e-3,h=0.0625,steps=100
b40	python move.py out.jsonl mode=throw,eps=1e-6,h=0.0625,steps=100
