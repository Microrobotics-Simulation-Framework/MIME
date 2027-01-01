r11r3d-am12	python fit3.py '{"scene":"ball-along","hb":0.25,"hr":0.9,"hg":0.2,"rg":0.8,"dt":0.0125}' out/r.json
r11r3d-am25	python fit3.py '{"scene":"ball-along","hb":0.25,"hr":0.9,"hg":0.2,"rg":0.8,"dt":0.025}' out/r.json
r11r3d-af25	python fit3.py '{"scene":"ball-along","hb":0.18,"hr":0.75,"hg":0.14,"rg":0.8,"lay":[0.02,0.04,0.07],"dt":0.025}' out/r.json
r11r3d-ac12	python fit3.py '{"scene":"ball-along","k":2,"hb":0.25,"hr":0.9,"hg":0.2,"rg":0.8,"dt":0.0125}' out/r.json
r11r3d-ac03	python fit3.py '{"scene":"ball-along","k":2,"hb":0.25,"hr":0.9,"hg":0.2,"rg":0.8,"dt":0.003125}' out/r.json
r11r3d-hm12	python fit3.py '{"scene":"ball-along","rho":1000,"hb":0.22,"hr":0.9,"hg":0.18,"rg":0.8,"lay":[0.01,0.025,0.06],"dt":0.0125}' out/r.json
r11r3d-hc12	python fit3.py '{"scene":"ball-along","rho":1000,"k":2,"hb":0.22,"hr":0.9,"hg":0.18,"rg":0.8,"lay":[0.01,0.025,0.06],"dt":0.0125}' out/r.json
r11r3d-rest	for h in 0.25 0.18; do for r in 100 1000; do python fit3.py '{"scene":"ball-along","rest":true,"dt":0.05,"rho":'$r',"hb":'$h',"hr":0.9,"hg":0.2,"lay":[0.01,0.03,0.07]}' out/r_${h}_$r.json; done; done
r11r3d-pm25	python fit3.py '{"scene":"balls-pass","hb":0.25,"hr":0.9,"hg":0.2,"rg":0.6,"dt":0.025}' out/r.json
