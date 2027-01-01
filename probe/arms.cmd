r11b3d-hpCb	python -W ignore m3.py '{"scene":"pass","rho":1000,"dt":0.05,"steps":20,"n":2,"lay":[0.04,0.2],"H":0.6,"zw":[],"far":5,"wall":3300,"keep":"out/state.npz"}' out/r.json st_hpC.npz
r11b3d-hM2	python -W ignore m3.py '{"scene":"along","rho":1000,"dt":0.025,"steps":40,"n":3,"lay":[0.04,0.2],"H":0.45,"zw":[0.02,0.08,0.25],"far":5,"wall":3300,"keep":"out/state.npz","ww":[0.03,0.12]}' out/r.json
r11b3d-tM2	python -W ignore m3.py '{"scene":"to","rho":100,"dt":0.025,"steps":40,"n":3,"lay":[0.2],"H":0.45,"zw":[0.05,0.2],"far":5,"wall":3300,"keep":"out/state.npz","ww":[0.06,0.22]}' out/r.json
