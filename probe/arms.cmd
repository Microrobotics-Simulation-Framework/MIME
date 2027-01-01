r10aps-12-a	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_straight3_13_tol1e-3_gtol1e-2.json rule=straight3 way=1 con=3 steps=10 alarm=0 tol=1e-3 gtol=1e-2
r10aps-12-b	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_noT_13_tol1e-3_gtol1e-2.json rule=noT way=1 con=3 steps=10 alarm=0 tol=1e-3 gtol=1e-2
