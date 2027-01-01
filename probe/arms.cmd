r11lie-1-a	mkdir -p out ; python lie.py out/k6_H_D128.json S1 HARD D.n=128
r11lie-1-b	mkdir -p out ; python lie.py out/k6_H_S32.json S1 HARD S.n=32
r11lie-1-c	mkdir -p out ; python lie.py out/k6_H_S64.json S1 HARD S.n=64
r11lie-1-d	mkdir -p out ; python lie.py out/k6_H_Dsn.json S1 HARD D.sn=.004
r11lie-1-e	mkdir -p out ; python lie.py out/k6_H_Dg.json S1 HARD D.g=.25
r11lie-1-f	mkdir -p out ; python lie.py out/k6_H_all.json S1 HARD D.n=128 S.n=32 D.sn=.004 D.g=.25 S.g=.25
r11lie-1-g	mkdir -p out ; python lie.py out/k6_H_gap.json S1 HARD gap=.05
r11lie-1-h	mkdir -p out ; python lie.py out/k6_H_K1.json S1 HARD K=1 at=1.05
r11lie-1-i	mkdir -p out ; python lie.py out/k6_H_K2.json S1 HARD K=2 at=1.05
r11lie-1-j	mkdir -p out ; python lie.py out/k6_H_law.json S1 HARD law=1 cd=.01 cl=.25
r11lie-1-k	mkdir -p out ; python lie.py out/k6_F_base.json S1 FLAGSHIP
