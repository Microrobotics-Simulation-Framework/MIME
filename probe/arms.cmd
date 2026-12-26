g1	python -W ignore run.py o.json lv=1:far2.5:50/1:box2.5:110/0.5:box0.8:59/0.25:edges0.3:39 n=6 beta=2.5 "ar=50,50,59,-;50,59,59,-;50,110,59,-;50,50,59,39;50,110,59,39"
g2	python -W ignore run.py o.json lv=1:all:50/0.5:box1.5:59/0.25:edges0.3:39 n=5 beta=2.5 "ar=50,59,-;50,59,39"
i1	for t in t01 t03; do python -W ignore run.py $t.json pose=$t n=5 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"; done
i2	for t in t05 t07; do python -W ignore run.py $t.json pose=$t n=5 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"; done
i3	for t in t09 t11; do python -W ignore run.py $t.json pose=$t n=5 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"; done
i4	for t in t13 t15; do python -W ignore run.py $t.json pose=$t n=5 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"; done
i5	for t in t19 t23; do python -W ignore run.py $t.json pose=$t n=5 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"; done
i6	python -W ignore run.py t01.json pose=t01 n=8 beta=2.5 cap=.25 lv=1:far2:30/1:box2:110 "ar=30,59;30,110;30,86"
