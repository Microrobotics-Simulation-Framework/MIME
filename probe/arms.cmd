st8	python -B t_static.py 8 1.5
st16	python -B t_static.py 16 1.5
st32	python -B t_static.py 32 1.5
dy1	mkdir -p out && python -B t_dyn.py 16 1 1.5 out/dy1.json 5,20,80,320,1280,5120
dy2	mkdir -p out && python -B t_dyn.py 16 0.01 1.5 out/dy2.json 5,20,80,320,1280,5120
dy4	mkdir -p out && python -B t_dyn.py 16 0.0001 1.5 out/dy4.json 5,20,80,320,1280,5120
proj	mkdir -p out && python -B t_proj.py out/proj.json
sliv	mkdir -p out && python -B t_sliver.py out/sliv.json
