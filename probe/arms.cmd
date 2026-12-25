mini	mkdir -p out && python -B t_dyn.py 8 0.01 1.5 out/dy.json 5,20 && python -B t_sliver.py out/sliv.json && python -B t_proj.py out/proj.json
