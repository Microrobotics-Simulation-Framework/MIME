r11b3d-rC2	python -W ignore w3.py '{"scene":"along","rho":100,"dt":0.025,"steps":40,"n":2,"lay":[0.2],"H":0.6,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","step":"rad"}' out/r.json
r11b3d-nC2	python -W ignore w3.py '{"scene":"along","rho":100,"dt":0.025,"steps":40,"n":2,"lay":[0.2],"H":0.6,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","step":"new"}' out/r.json
r11b3d-rC4	python -W ignore w3.py '{"scene":"along","rho":100,"dt":0.0125,"steps":80,"n":2,"lay":[0.2],"H":0.6,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","step":"rad"}' out/r.json
r11b3d-nM	python -W ignore w3.py '{"scene":"along","rho":100,"dt":0.05,"steps":20,"n":3,"lay":[0.2],"H":0.45,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","ww":[0.06,0.22],"step":"new"}' out/r.json
