r11r3d-sHa	for h in 0.05 0.025; do python fit3.py '{"scene":"ball-along","rho":1000,"hb":0.22,"hr":0.9,"hg":0.18,"rg":0.8,"lay":[0.01,0.025,0.06],"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sHp	for h in 0.05 0.025; do python fit3.py '{"scene":"balls-pass","rho":1000,"hb":0.23,"hr":0.9,"hg":0.18,"rg":0.6,"lay":[0.01,0.025,0.06],"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sHt	for h in 0.05 0.025; do python fit3.py '{"scene":"ball-to","rho":1000,"hb":0.2,"hr":0.8,"hg":0.15,"rg":0.8,"lay":[0.01,0.025,0.06],"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sHw	for h in 0.05 0.025; do python fit3.py '{"scene":"cube-to","rho":1000,"grade":0.5,"hb":0.3,"he":0.12,"hr":1.0,"lay":[0.01,0.03],"order":1,"dt":'$h'}' out/r_$h.json; done
r11r3d-sHc	for h in 0.05 0.025; do python fit3.py '{"scene":"cube-along","rho":1000,"hb":0.35,"he":0.12,"hr":1.3,"grade":0.5,"lay":[0.01,0.03],"order":1,"dt":'$h'}' out/r_$h.json; done
