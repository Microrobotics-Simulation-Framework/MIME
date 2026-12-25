d1	for g in 0.1 0.01; do python -W ignore run.py f$g.json gap=$g n=5 beta=2.5 lv=1:far0.8:59/1:box0.8:110 "ar=30,59;30,110;59,110"; done
d2	for g in 0.1 0.01; do python -W ignore run.py f$g.json gap=$g n=5 beta=2.5 lv=1:far1.25:59/1:box1.25:110 "ar=30,59;30,110;59,110"; done
d3	for z in 21 22 23; do for g in 0.1 0.01; do python -W ignore run.py f$g-$z.json gap=$g org=$z n=5 beta=2.5 lv=1:far1.25:30/1:box1.25:110 "ar=30,59;30,86;30,110"; done; done
d4	for g in 0.03 0.003; do for z in 21 22; do python -W ignore run.py f$g-$z.json gap=$g org=$z n=5 beta=2.5 lv=1:far1.25:30/1:box1.25:110 "ar=30,59;30,86;30,110"; done; done
d5	python -W ignore steps.py o.json 0.1 b 59:1.25:59 30:1.25:110
d6	python -W ignore steps.py o.json 0.01 b 59:1.25:59 30:1.25:110
