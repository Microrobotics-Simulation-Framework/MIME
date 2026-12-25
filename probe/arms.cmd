r8a	python -W ignore rows.py slab 8 p,a:1e-3,d:1e-1,d:1e-2 0,0.01,0.1,1 0.3,1e-1,1e-2,1e-3 out.json
r8b	python -W ignore rows.py slab 8 p,a:1e-3,d:1e-1,d:1e-2 0,0.01,0.1,1 1e-4,1e-5,1e-6 out.json
r8n	python -W ignore rows.py none 8 p 0,0.01,0.1,1 0 out.json
r8neg	python -W ignore rows.py slab 8 p,d:1e-1 0,0.01,0.1,1 -0.3,-1e-3 out.json
r16a	python -W ignore rows.py slab 16 p,d:1e-1 0,0.1 1e-2,1e-4 out.json
r16b	python -W ignore rows.py slab 16 p,d:1e-1 0,0.1 1e-6 out.json
rbox	python -W ignore rows.py boxmix 8 p,d:1e-1 0,0.01,0.1,1 1e-1,1e-2,1e-3 out.json
rch	python -W ignore rows.py chan 8 p,d:1e-1 0,0.01,0.1,1 0.3,0.03,0.003 out.json
