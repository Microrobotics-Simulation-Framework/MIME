r10atm-t1	python run1.py turn1e-3,turn1e-4 100 .6 end,half
r10atm-t2	python run1.py turn1e-4 1000 .6 end,half
r10atm-ov1	python run1.py over1e-2_1,over1e-3_1 100 1.2 end,half,half_noT
r10atm-ov2	python run1.py over1e-2_4,over1e-3_4 1000 1.2 end,half,half_noT
r10atm-obA	python run1.py obl,obl2,graze 100 1. half,half_noT,start
r10atm-obB	python run1.py obl,obl2,graze 1000 1. half,half_noT,start
r10atm-obE	python run1.py obl2,graze 100 1. end
r10atm-obF	python run1.py obl,obl2,graze 1000 1. end
r10atm-wl	python run1.py head,wall,roll,row,corner,corner2 100 1. half,end
r10atm-wh	python run1.py head,wall,roll,row,corner,corner2 1000 1. half,end
r10atm-c1	python count.py 100 .05
r10atm-c2	python count.py 1000 .05
