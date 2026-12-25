b10	python move.py out.jsonl mode=spin,ratio=0.5,nl=0,h=0.25,turns=3
b11	python move.py out.jsonl mode=spin,ratio=0.5,nl=1,h=0.25,turns=3
b12	python move.py out.jsonl mode=spin,ratio=0.9,nl=0,h=0.25,turns=3
b13	python move.py out.jsonl mode=spin,ratio=0.9,nl=1,h=0.25,turns=3
b14	python move.py out.jsonl mode=spin,ratio=1.2,nl=0,h=0.25,turns=3
b15	python move.py out.jsonl mode=spin,ratio=1.2,nl=1,h=0.25,turns=3
b16	python move.py out.jsonl mode=spin,ratio=2.0,nl=0,h=0.25,turns=3
b17	python move.py out.jsonl mode=spin,ratio=2.0,nl=1,h=0.25,turns=3
b18	python move.py out.jsonl mode=spin,ratio=1.2,nl=0,h=0.125,turns=1.5
b19	python move.py out.jsonl mode=spin,ratio=1.2,nl=1,h=0.125,turns=1.5
b20	python move.py out.jsonl mode=throw,eps=0,h=0.125,steps=100,f32=0 mode=throw,eps=1e-2,h=0.125,steps=100,f32=0
b21	python move.py out.jsonl mode=throw,eps=0,h=0.125,steps=100,f32=1 mode=throw,eps=1e-2,h=0.125,steps=100,f32=1
b22	python move.py out.jsonl mode=throw,eps=1e-3,h=0.125,steps=100,f32=0 mode=throw,eps=1e-4,h=0.125,steps=100,f32=0
b23	python move.py out.jsonl mode=throw,eps=1e-3,h=0.125,steps=100,f32=1 mode=throw,eps=1e-4,h=0.125,steps=100,f32=1
