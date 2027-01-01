r11r3d-sFe	for h in 0.05 0.025; do python fit3.py '{"scene":"cube-along-1","squeeze":0.1,"grade":0.5,"hb":0.35,"he":0.12,"hr":1.3,"lay":[0.02],"order":1,"dt":'$h'}' out/r_$h.json; done
