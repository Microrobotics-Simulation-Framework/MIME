r11b3d-tMb	python -W ignore m3.py '{"scene":"to","rho":100,"dt":0.05,"steps":20,"n":3,"lay":[0.2],"H":0.45,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","ww":[0.06,0.22]}' out/r.json st_tM.npz
r11b3d-pM	python -W ignore m3.py '{"scene":"pass","rho":100,"dt":0.05,"steps":20,"n":3,"lay":[0.2],"H":0.5,"zw":[],"far":5,"wall":3300,"keep":"out/state.npz"}' out/r.json
