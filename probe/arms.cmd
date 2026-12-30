r8cub-t50c	timeout 155m python run.py cubl-50-.03125 t50c.json T=1 start=soft h=.6666666667 again=0 save=t50c_state.npz ; true
r8cub-t50d	timeout 155m python run.py cubl-50-.015625 t50d.json T=.5 start=soft h=.6666666667 again=0 save=t50d_state.npz ; true
r8cub-w50c	python run.py cubl-50-.03125 w50c.json T=1 start=soft
r8cub-w50d	timeout 155m python run.py cubl-50-.015625 w50d.json T=1 start=soft again=0 save=w50d_state.npz ; true
r8cub-w50e	timeout 155m python run.py cubl-50-.0078125 w50e.json T=.5 start=soft again=0 save=w50e_state.npz ; true
r8cub-t05	timeout 155m sh -c "python run.py cubl-.5-.1 t05a.json T=.8 start=soft h=.6666666667 again=0 ; python run.py cubl-.5-.05 t05b.json T=.8 start=soft h=.6666666667 again=0" ; true
r8cub-w05	timeout 155m sh -c "python run.py cubl-.5-.1 w05a.json T=.8 start=soft again=0 ; python run.py cubl-.5-.05 w05b.json T=.8 start=soft again=0 ; python run.py cubl-.5-.025 w05c.json T=.8 start=soft again=0" ; true
