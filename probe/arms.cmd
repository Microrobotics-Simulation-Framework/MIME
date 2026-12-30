r8cub-p1	timeout 142m python run.py cubl-50-.03125 h50c2.json T=.8125 start=soft h=.5 again=0 load0=h50c_state.npz save=h50c2_state.npz ; true
r8cub-p2	timeout 142m python run.py cubl-50-.03125 t50c2.json T=.8125 start=soft h=.6666666667 again=0 load0=t50c_state.npz ; true
r8cub-p3	timeout 142m python run.py cubl-50-.03125 t50c4.json T=.8125 start=soft h=.6666666667 again=0 n=4 load0=t50c_state.npz ; true
r8cub-p4	timeout 142m python run.py cubl-50-.03125 w50c4.json T=.8125 start=soft again=0 n=4 ; true
r8cub-p5	timeout 142m python run.py cubl-50-.015625 t50d2.json T=.75 start=soft h=.6666666667 again=0 load0=t50d_state.npz ; true
