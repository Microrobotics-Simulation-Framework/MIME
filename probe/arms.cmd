r11r3d-ce24	python fit3.py '{"scene":"cube-along","hb":0.35,"he":0.24,"hr":1.3,"grade":0.5,"lay":[0.04],"dt":0.025}' out/r.json
r11r3d-ce12	python fit3.py '{"scene":"cube-along","hb":0.35,"he":0.12,"hr":1.3,"grade":0.5,"lay":[0.04],"dt":0.025}' out/r.json
r11r3d-ce06	python fit3.py '{"scene":"cube-along","hb":0.35,"he":0.06,"hr":1.3,"grade":0.5,"lay":[0.04],"dt":0.025}' out/r.json
r11r3d-cb12	python fit3.py '{"scene":"cube-along","hb":0.3,"he":0.12,"hr":1.1,"grade":0.5,"lay":[0.025,0.06],"dt":0.0125}' out/r.json
r11r3d-cc12	python fit3.py '{"scene":"cube-along","k":2,"hb":0.3,"he":0.2,"hr":1.3,"grade":0.5,"lay":[0.025,0.06],"dt":0.0125}' out/r.json
r11r3d-cc03	python fit3.py '{"scene":"cube-along","k":2,"hb":0.3,"he":0.2,"hr":1.3,"grade":0.5,"lay":[0.025,0.06],"dt":0.003125}' out/r.json
r11r3d-crst	for h in 0.24 0.12 0.06; do for r in 100 1000; do python fit3.py '{"scene":"cube-along","rest":true,"dt":0.05,"rho":'$r',"hb":0.35,"he":'$h',"hr":1.3,"grade":0.5,"lay":[0.01,0.03]}' out/r_${h}_$r.json; done; done
