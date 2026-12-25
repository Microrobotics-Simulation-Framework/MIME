y1_3	python -W ignore sf.py out y:0.1:1:0 --theta .3 --tail _t.3 --limit 130
y1_1	python -W ignore sf.py out y:0.1:1:0 --theta .1 --tail _t.1 --limit 130
y03_3	python -W ignore sf.py out y:0.03:1:0 --theta .3 --tail _t.3 --limit 130
y03_1	python -W ignore sf.py out y:0.03:1:0 --theta .1 --tail _t.1 --limit 130
y01_3	python -W ignore sf.py out y:0.01:1:0 --theta .3 --tail _t.3 --limit 130
y01_1	python -W ignore sf.py out y:0.01:1:0 --theta .1 --tail _t.1 --limit 130
y003_3	python -W ignore sf.py out y:0.003:1:0 --theta .3 --tail _t.3 --limit 130
y003_1	python -W ignore sf.py out y:0.003:1:0 --theta .1 --tail _t.1 --limit 130
z1_03	python -W ignore sf.py out y:0.03:1:1 --limit 130
z1_03_3	python -W ignore sf.py out y:0.03:1:1 --theta .3 --tail _t.3 --limit 130
z1_03_1	python -W ignore sf.py out y:0.03:1:1 --theta .1 --tail _t.1 --limit 130
z1_003	python -W ignore sf.py out y:0.003:1:1 --limit 130
z1_003_3	python -W ignore sf.py out y:0.003:1:1 --theta .3 --tail _t.3 --limit 130
z1_003_1	python -W ignore sf.py out y:0.003:1:1 --theta .1 --tail _t.1 --limit 130
z2_03	python -W ignore sf.py out y:0.03:1:2 --limit 130
z2_03_3	python -W ignore sf.py out y:0.03:1:2 --theta .3 --tail _t.3 --limit 130
z2_03_1	python -W ignore sf.py out y:0.03:1:2 --theta .1 --tail _t.1 --limit 130
z2_003	python -W ignore sf.py out y:0.003:1:2 --limit 130
z2_003_3	python -W ignore sf.py out y:0.003:1:2 --theta .3 --tail _t.3 --limit 130
z2_003_1	python -W ignore sf.py out y:0.003:1:2 --theta .1 --tail _t.1 --limit 130
o0	python -W ignore sf.py out o:0 --limit 130 && python -W ignore sf.py out o:0 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:0 --theta .1 --tail _t.1 --limit 130
o1	python -W ignore sf.py out o:1 --limit 130 && python -W ignore sf.py out o:1 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:1 --theta .1 --tail _t.1 --limit 130
o2	python -W ignore sf.py out o:2 --limit 130 && python -W ignore sf.py out o:2 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:2 --theta .1 --tail _t.1 --limit 130
o3	python -W ignore sf.py out o:3 --limit 130 && python -W ignore sf.py out o:3 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:3 --theta .1 --tail _t.1 --limit 130
o4	python -W ignore sf.py out o:4 --limit 130 && python -W ignore sf.py out o:4 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:4 --theta .1 --tail _t.1 --limit 130
o5	python -W ignore sf.py out o:5 --limit 130 && python -W ignore sf.py out o:5 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:5 --theta .1 --tail _t.1 --limit 130
o6	python -W ignore sf.py out o:6 --limit 130 && python -W ignore sf.py out o:6 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:6 --theta .1 --tail _t.1 --limit 130
o7	python -W ignore sf.py out o:7 --limit 130 && python -W ignore sf.py out o:7 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:7 --theta .1 --tail _t.1 --limit 130
o8	python -W ignore sf.py out o:8 --limit 130 && python -W ignore sf.py out o:8 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:8 --theta .1 --tail _t.1 --limit 130
o9	python -W ignore sf.py out o:9 --limit 130 && python -W ignore sf.py out o:9 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out o:9 --theta .1 --tail _t.1 --limit 130
b1	python -W ignore sf.py out bx:0.03:1:2 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out bx:0.03:1:2 --theta .1 --tail _t.1 --limit 130 && python -W ignore sf.py out bx:0.003:1:4 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out bx:0.003:1:4 --theta .1 --tail _t.1 --limit 130 && python -W ignore sf.py out fl:0.003:1:6 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out fl:0.003:1:6 --theta .1 --tail _t.1 --limit 130 && python -W ignore sf.py out bx:0.1:1:2 --theta .3 --tail _t.3 --limit 130 && python -W ignore sf.py out bx:0.1:1:2 --theta .1 --tail _t.1 --limit 130
t1	python -W ignore sf.py out th:h:m:0.03 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:h:m:0.03 --theta .3 --tail _t.3 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:h:e:0.001 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:h:e:0.001 --theta .3 --tail _t.3 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:u:v:0.1 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:u:v:0.1 --theta .3 --tail _t.3 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:t:m:0.01 --limit 130 --loads body,lift,unit && python -W ignore sf.py out th:t:m:0.01 --theta .3 --tail _t.3 --limit 130 --loads body,lift,unit
