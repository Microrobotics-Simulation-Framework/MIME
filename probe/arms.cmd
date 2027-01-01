r11r3d-sFa	for h in 0.05 0.025; do python fit3.py '{"scene":"ball-along","hb":0.25,"hr":0.9,"hg":0.2,"rg":0.8,"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sFp	for h in 0.05 0.025; do python fit3.py '{"scene":"balls-pass","hb":0.25,"hr":0.9,"hg":0.2,"rg":0.6,"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sFt	for h in 0.05 0.025; do python fit3.py '{"scene":"ball-to","hb":0.2,"hr":0.8,"hg":0.15,"rg":0.8,"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sFw	for h in 0.05 0.025; do python fit3.py '{"scene":"cube-to","grade":0.5,"hb":0.3,"he":0.12,"hr":1.0,"lay":[0.03,0.06],"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sFc	for h in 0.05 0.025; do python fit3.py '{"scene":"cube-along","hb":0.35,"he":0.12,"hr":1.3,"grade":0.5,"lay":[0.04],"order":1,"dt":'$h'}' out/r_$h.json; done
