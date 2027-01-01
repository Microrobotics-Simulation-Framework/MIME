r11b3d-hF	python -W ignore m3.py '{"scene":"along","rho":1000,"dt":0.05,"steps":20,"n":4,"lay":[0.04,0.2],"H":0.55,"zw":[0.02,0.08,0.25],"far":5,"wall":3300,"keep":"out/state.npz"}' out/r.json
r11b3d-htC	python -W ignore m3.py '{"scene":"to","rho":1000,"dt":0.05,"steps":20,"n":2,"lay":[0.04,0.2],"H":0.6,"zw":[0.02,0.08,0.25],"far":5,"wall":3300,"keep":"out/state.npz"}' out/r.json
r11b3d-htM	python -W ignore m3.py '{"scene":"to","rho":1000,"dt":0.05,"steps":20,"n":3,"lay":[0.04,0.2],"H":0.45,"zw":[0.02,0.08,0.25],"far":5,"wall":3300,"keep":"out/state.npz","ww":[0.03,0.12]}' out/r.json
r11b3d-pC2	python -W ignore m3.py '{"scene":"pass","rho":100,"dt":0.025,"steps":40,"n":2,"lay":[0.2],"H":0.6,"zw":[],"far":5,"wall":3300,"keep":"out/state.npz"}' out/r.json
